"""Customer 360: cross-sell propensity on UCI Bank Marketing (45,211 records).

Target: did the customer subscribe to a term deposit (y). `duration` is dropped at ingestion
(call length is only known after the outcome -> leakage). Two candidates are compared by 5-fold
CV on the training split; the winner is evaluated once on a 20% hold-out. Every customer then
gets an out-of-fold score (from a model that never saw them) and is ranked into a lead list for
relationship managers.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

NUM = ["age", "balance", "day", "campaign", "pdays", "previous"]
CAT = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
OFFER = "Term Deposit"


def build_pipeline(kind: str) -> Pipeline:
    num = StandardScaler() if kind == "logreg" else "passthrough"
    pre = ColumnTransformer([("num", num, NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    clf = (LogisticRegression(max_iter=3000, class_weight="balanced") if kind == "logreg" else
           HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, early_stopping=True,
                                          random_state=config.RANDOM_STATE))
    return Pipeline([("pre", pre), ("clf", clf)])


def lift_table(y: np.ndarray, score: np.ndarray, bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "score": score}).sort_values("score", ascending=False).reset_index(drop=True)
    d["decile"] = (np.arange(len(d)) * bins // len(d)) + 1
    base = d["y"].mean()
    t = d.groupby("decile").agg(customers=("y", "size"), conversions=("y", "sum"),
                                min_score=("score", "min"), max_score=("score", "max")).reset_index()
    t["conversion_rate"] = t["conversions"] / t["customers"]
    t["lift"] = t["conversion_rate"] / base
    t["cum_customers_pct"] = t["customers"].cumsum() / t["customers"].sum()
    t["cum_conversions_captured_pct"] = t["conversions"].cumsum() / t["conversions"].sum()
    return t


def train(df: pd.DataFrame, verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    X, y = df[NUM + CAT], (df["y"] == "yes").astype(int).to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE)
    cv = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE)

    cv_scores = {}
    for kind in ("logreg", "gbm"):
        oof = cross_val_predict(build_pipeline(kind), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        cv_scores[kind] = {"cv_roc_auc": roc_auc_score(ytr, oof), "cv_pr_auc": average_precision_score(ytr, oof)}
        log(f"[propensity] {kind}: CV ROC-AUC {cv_scores[kind]['cv_roc_auc']:.4f}, PR-AUC {cv_scores[kind]['cv_pr_auc']:.4f}")
    best = max(cv_scores, key=lambda k: cv_scores[k]["cv_pr_auc"])

    model = build_pipeline(best).fit(Xtr, ytr)
    s_te = model.predict_proba(Xte)[:, 1]
    holdout_lift = lift_table(yte, s_te)
    metrics = {"selected_model": best, "cv": cv_scores, "holdout_roc_auc": roc_auc_score(yte, s_te),
               "holdout_pr_auc": average_precision_score(yte, s_te), "base_conversion_rate": float(y.mean()),
               "holdout_top_decile_lift": float(holdout_lift.loc[0, "lift"]),
               "holdout_top_2_deciles_capture": float(holdout_lift.loc[1, "cum_conversions_captured_pct"])}
    log(f"[propensity] selected {best}: hold-out ROC-AUC {metrics['holdout_roc_auc']:.4f}, "
        f"top-decile lift {metrics['holdout_top_decile_lift']:.2f}x")

    # Out-of-fold scores for every customer -> lead list
    oof_all = cross_val_predict(build_pipeline(best), X, y, cv=cv, method="predict_proba")[:, 1]
    leads = df[["customer_ref", "age", "job", "balance", "housing", "loan", "contact", "poutcome"]].copy()
    leads["age_band"] = pd.cut(leads.pop("age"), [0, 25, 35, 45, 55, 65, 120],
                               labels=["<25", "25-34", "35-44", "45-54", "55-64", "65+"], right=False).astype(str)
    leads["propensity"] = oof_all
    leads["converted"] = y
    leads = leads.sort_values("propensity", ascending=False).reset_index(drop=True)
    leads["rank"] = np.arange(1, len(leads) + 1)
    leads["decile"] = (np.arange(len(leads)) * 10 // len(leads)) + 1
    leads["priority"] = np.select([leads["decile"] <= 1, leads["decile"] <= 3], ["Hot", "Warm"], "Cold")
    leads["next_best_offer"] = OFFER
    leads["suggested_channel"] = np.where(leads["contact"] == "telephone", "telephone", "cellular")
    leads["prior_campaign_success"] = (leads.pop("poutcome") == "success").astype(int)
    leads = leads.drop(columns=["contact"])

    final = build_pipeline(best).fit(X, y)   # deployable model for scoring new customers
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, config.MODEL_DIR / "propensity_model.joblib")
    return {"metrics": metrics, "leads": leads, "lift_holdout": holdout_lift, "lift_all_oof": lift_table(y, oof_all)}


def run() -> None:
    res = train(pd.read_parquet(config.BANK_MASKED))
    res["leads"].to_parquet(config.LEADS_SCORED, index=False)
    res["leads"].head(1000).to_csv(config.REPORTS / "rm_top_1000_leads.csv", index=False)
    res["lift_holdout"].to_csv(config.REPORTS / "propensity_lift_holdout.csv", index=False)
    res["lift_all_oof"].to_csv(config.REPORTS / "propensity_lift_oof.csv", index=False)
    (config.MODEL_DIR / "propensity_meta.json").write_text(json.dumps(res["metrics"], indent=2, default=float))
    (config.REPORTS / "propensity_metrics.json").write_text(json.dumps(res["metrics"], indent=2, default=float))
    m = res["metrics"]
    lt = res["lift_holdout"]
    lines = "\n".join(f"| {int(r.decile)} | {int(r.customers):,} | {int(r.conversions):,} | "
                      f"{100 * r.conversion_rate:.1f}% | {r.lift:.2f}x | {100 * r.cum_conversions_captured_pct:.1f}% |"
                      for r in lt.itertuples())
    (config.REPORTS / "propensity_model_card.md").write_text(f"""# Cross-Sell Propensity Model: Model Card

* **Data:** UCI Bank Marketing (bank-full), {len(res['leads']):,} customers; target = term-deposit subscription
* **Leakage control:** `duration` (call length) dropped; it is known only after the outcome
* **Selected model:** {m['selected_model']} (by 5-fold CV PR-AUC: {json.dumps({k: round(v['cv_pr_auc'], 4) for k, v in m['cv'].items()})})
* **Hold-out (20%):** ROC-AUC {m['holdout_roc_auc']:.4f}, PR-AUC {m['holdout_pr_auc']:.4f}, base conversion {100 * m['base_conversion_rate']:.1f}%

## Hold-out gains table

| Decile | Customers | Conversions | Conversion rate | Lift | Cumulative conversions captured |
|---|---|---|---|---|---|
{lines}

Calling the top 20% of ranked customers captures {100 * m['holdout_top_2_deciles_capture']:.1f}% of all conversions.
RM lead list: `reports/rm_top_1000_leads.csv` (pseudonymised `customer_ref`, age shown as a band).
""", encoding="utf-8")
    print(f"[propensity] reports written to {config.REPORTS}")
