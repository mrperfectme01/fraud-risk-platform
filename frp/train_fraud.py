"""Train the fraud-risk scoring model and tune decision thresholds to false-positive budgets.

Design:
  * Out-of-time split on `step` (70% train / 15% validation / 15% test), as in production
    where the model is always scoring the future.
  * Gradient-boosted trees (HistGradientBoosting) vs a logistic-regression baseline.
  * Thresholds are chosen on validation so that at most FPR_BUDGET_STEP_UP (1%) of legit
    transactions are challenged and at most FPR_BUDGET_BLOCK (0.1%) are blocked; fraud recall
    at those budgets is the headline metric, reported on the untouched test period.
  * The full decision engine (model + RBI-mapped rules) is evaluated on test too.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .controls import decide, effectiveness
from .features import ALL_FEATURES, FEATURES, add_behavioural_state, build_features


def time_split(df: pd.DataFrame, train_frac=0.70, val_frac=0.15):
    df = df.sort_values("step", kind="stable").reset_index(drop=True)
    i1, i2 = int(len(df) * train_frac), int(len(df) * (train_frac + val_frac))
    return df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]


def threshold_at_fpr(y: np.ndarray, scores: np.ndarray, budget: float) -> float:
    """Smallest threshold t such that flagging `score > t` hits at most budget * n_legit legit txns."""
    neg = np.sort(scores[y == 0])
    k = int(np.floor(budget * len(neg)))
    if k >= len(neg):
        return -np.inf
    return float(neg[len(neg) - k - 1])


def rates_at(y: np.ndarray, flagged: np.ndarray, amount: np.ndarray) -> dict:
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    return {"recall": tp / max(int(y.sum()), 1),
            "fpr": fp / max(int((y == 0).sum()), 1),
            "precision": tp / max(tp + fp, 1),
            "fraud_amount_recall": float(amount[flagged & (y == 1)].sum() / max(amount[y == 1].sum(), 1e-9)),
            "tp": tp, "fp": fp}


def train(df: pd.DataFrame, model_dir: Path = config.MODEL_DIR, baseline_max_rows: int = 1_000_000,
          verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    tr, va, te = time_split(df)
    Xtr, ytr = build_features(tr), tr["isFraud"].to_numpy()
    Xva, yva = build_features(va), va["isFraud"].to_numpy()
    Xte, yte = build_features(te), te["isFraud"].to_numpy()
    log(f"[fraud] train {len(tr):,} ({ytr.sum():,} fraud) | val {len(va):,} ({yva.sum():,}) | "
        f"test {len(te):,} ({yte.sum():,})")

    t0 = time.time()
    gbm = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=31,
                                         l2_regularization=1.0, early_stopping=True,
                                         validation_fraction=0.1, n_iter_no_change=25,
                                         random_state=config.RANDOM_STATE)
    gbm.fit(Xtr, ytr)
    log(f"[fraud] GBM trained in {time.time() - t0:.0f}s ({gbm.n_iter_} iterations)")

    # Benchmark with post-transaction balances: shows the leakage ceiling; never deployed.
    bench = HistGradientBoostingClassifier(**gbm.get_params()).fit(build_features(tr, ALL_FEATURES), ytr)
    b_va = bench.predict_proba(build_features(va, ALL_FEATURES))[:, 1]
    b_te = bench.predict_proba(build_features(te, ALL_FEATURES))[:, 1]
    b_t = threshold_at_fpr(yva, b_va, config.FPR_BUDGET_STEP_UP)

    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = np.arange(len(Xtr))
    if len(idx) > baseline_max_rows:   # keep every fraud, subsample legit
        idx = np.concatenate([np.flatnonzero(ytr == 1),
                              rng.choice(np.flatnonzero(ytr == 0), baseline_max_rows, replace=False)])
    Xlog = lambda X: np.sign(X) * np.log1p(np.abs(X))   # noqa: E731  tame heavy-tailed balances
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    lr.fit(Xlog(Xtr.iloc[idx].to_numpy(float)), ytr[idx])

    s_va = gbm.predict_proba(Xva)[:, 1]
    s_te = gbm.predict_proba(Xte)[:, 1]
    t_step = threshold_at_fpr(yva, s_va, config.FPR_BUDGET_STEP_UP)
    t_block = threshold_at_fpr(yva, s_va, config.FPR_BUDGET_BLOCK)
    lr_va = lr.predict_proba(Xlog(Xva.to_numpy(float)))[:, 1]
    lr_te = lr.predict_proba(Xlog(Xte.to_numpy(float)))[:, 1]
    lr_t = threshold_at_fpr(yva, lr_va, config.FPR_BUDGET_STEP_UP)

    amt_te = te["amount"].to_numpy(float)
    metrics = {
        "gbm": {"roc_auc": roc_auc_score(yte, s_te), "pr_auc": average_precision_score(yte, s_te),
                "at_step_up_budget": rates_at(yte, s_te > t_step, amt_te),
                "at_block_budget": rates_at(yte, s_te > t_block, amt_te)},
        "logreg_baseline": {"roc_auc": roc_auc_score(yte, lr_te), "pr_auc": average_precision_score(yte, lr_te),
                            "at_step_up_budget": rates_at(yte, lr_te > lr_t, amt_te)},
        "hard_cases": {   # fraud that does NOT drain the exact balance: the cases a simple rule misses
            "test_frauds": int(((yte == 1) & (Xte["orig_drained"].to_numpy() == 0)).sum()),
            "share_of_test_fraud": float(((yte == 1) & (Xte["orig_drained"].to_numpy() == 0)).sum() / max(yte.sum(), 1)),
            "recall_at_step_up": float((s_te[(yte == 1) & (Xte["orig_drained"].to_numpy() == 0)] > t_step).mean()),
            "recall_at_block": float((s_te[(yte == 1) & (Xte["orig_drained"].to_numpy() == 0)] > t_block).mean()),
            "legit_drain_rate": float(Xte["orig_drained"].to_numpy()[yte == 0].mean()),
        },
        "post_txn_benchmark": {"roc_auc": roc_auc_score(yte, b_te), "pr_auc": average_precision_score(yte, b_te),
                               "at_step_up_budget": rates_at(yte, b_te > b_t, amt_te)},
    }

    # Full decision engine (model + rules) on the test period
    watchlist = set(tr.loc[tr["isFraud"] == 1, "nameDest"].astype(str))
    te_state = add_behavioural_state(te)
    decisions, reasons, hits = decide(te_state, s_te, t_step, t_block, watchlist)
    legit = yte == 0
    engine = {
        "decision_counts": {k: int(v) for k, v in pd.Series(decisions).value_counts().items()},
        "fraud_recall_any_intervention": float(((decisions != "allow") & ~legit).sum() / max((~legit).sum(), 1)),
        "fraud_recall_blocked": float(((decisions == "block") & ~legit).sum() / max((~legit).sum(), 1)),
        "false_decline_rate": float(((decisions == "block") & legit).sum() / max(legit.sum(), 1)),
        "step_up_friction_rate": float(((decisions == "step_up") & legit).sum() / max(legit.sum(), 1)),
        "fraud_amount_total": float(amt_te[~legit].sum()),
        "fraud_amount_blocked": float(amt_te[(decisions == "block") & ~legit].sum()),
        "fraud_amount_stepped_up": float(amt_te[(decisions == "step_up") & ~legit].sum()),
        "fraud_amount_allowed": float(amt_te[(decisions == "allow") & ~legit].sum()),
    }
    metrics["decision_engine"] = engine
    ctrl_eff = effectiveness(hits, yte, amt_te)

    # Permutation importance on a validation sample (all fraud + up to 30k legit)
    sel = np.concatenate([np.flatnonzero(yva == 1),
                          rng.choice(np.flatnonzero(yva == 0), min(30_000, int((yva == 0).sum())), replace=False)])
    pi = permutation_importance(gbm, Xva.iloc[sel], yva[sel], scoring="average_precision",
                                n_repeats=3, random_state=config.RANDOM_STATE, n_jobs=1)
    importance = (pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    joblib.dump(gbm, model_dir / "fraud_model.joblib")
    version = hashlib.sha256((model_dir / "fraud_model.joblib").read_bytes()).hexdigest()[:12]
    meta = {"model_version": version, "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "algorithm": "HistGradientBoostingClassifier", "features": FEATURES,
            "thresholds": {"step_up": t_step, "block": t_block},
            "fpr_budgets": {"step_up": config.FPR_BUDGET_STEP_UP, "block": config.FPR_BUDGET_BLOCK},
            "split": {"train_rows": len(tr), "val_rows": len(va), "test_rows": len(te),
                      "test_first_step": int(te["step"].min())},
            "metrics": metrics}
    (model_dir / "fraud_model_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    (model_dir / "mule_watchlist.json").write_text(json.dumps(sorted(watchlist)))

    scored = te[["step", "type", "amount", "nameOrig", "nameDest", "isFraud"]].copy()
    scored["risk_score"] = s_te
    scored["decision"] = decisions
    scored["reasons"] = reasons
    log(f"[fraud] test ROC-AUC {metrics['gbm']['roc_auc']:.4f} | PR-AUC {metrics['gbm']['pr_auc']:.4f} | "
        f"recall @1% FPR {metrics['gbm']['at_step_up_budget']['recall']:.3f} | "
        f"recall @0.1% FPR {metrics['gbm']['at_block_budget']['recall']:.3f} | hard-case recall @1% FPR "
        f"{metrics['hard_cases']['recall_at_step_up']:.3f} (n={metrics['hard_cases']['test_frauds']})")
    return {"meta": meta, "scored_test": scored, "controls": ctrl_eff, "importance": importance}


def write_reports(result: dict, source: str) -> None:
    meta, m = result["meta"], result["meta"]["metrics"]
    result["scored_test"].to_parquet(config.FRAUD_TEST_SCORED, index=False)
    result["controls"].to_csv(config.REPORTS / "control_effectiveness.csv", index=False)
    result["importance"].to_csv(config.REPORTS / "fraud_feature_importance.csv", index=False)
    g, b, e, pb, hc = (m["gbm"], m["logreg_baseline"], m["decision_engine"], m["post_txn_benchmark"],
                       m["hard_cases"])
    pct = lambda x: f"{100 * x:.2f}%"   # noqa: E731
    card = f"""# Fraud-Risk Scoring Model: Model Card

* **Data source:** {source}
* **Model version:** `{meta['model_version']}`, trained {meta['trained_at_utc']}
* **Algorithm:** {meta['algorithm']} on {len(meta['features'])} engineered features, all known at authorisation time (before the payment posts)
* **Split:** out-of-time on `step`: train {meta['split']['train_rows']:,} / validation {meta['split']['val_rows']:,} / test {meta['split']['test_rows']:,} rows

## Test-period performance

| Model | ROC-AUC | PR-AUC | Fraud recall @ {pct(config.FPR_BUDGET_STEP_UP)} FPR | Precision @ that FPR |
|---|---|---|---|---|
| Gradient boosting | {g['roc_auc']:.4f} | {g['pr_auc']:.4f} | {pct(g['at_step_up_budget']['recall'])} | {pct(g['at_step_up_budget']['precision'])} |
| Logistic regression (baseline) | {b['roc_auc']:.4f} | {b['pr_auc']:.4f} | {pct(b['at_step_up_budget']['recall'])} | {pct(b['at_step_up_budget']['precision'])} |
| *Benchmark: + post-transaction balances (not deployable)* | {pb['roc_auc']:.4f} | {pb['pr_auc']:.4f} | {pct(pb['at_step_up_budget']['recall'])} | {pct(pb['at_step_up_budget']['precision'])} |

**Why the benchmark is excluded:** `newbalanceOrig` / `newbalanceDest` are balances *after* the payment posts, so
they do not exist when a real-time decision is made. In PaySim they also encode how the simulator books fraud
versus legitimate payments (balance arithmetic is consistent for almost all fraud and inconsistent for most
legit transfers), which inflates scores to near-perfect. The deployed model uses pre-transaction data only.

## Hard cases: fraud that does not drain the full balance

{pct(1 - hc['share_of_test_fraud'])} of test-period fraud moves the customer's *exact* available balance, a pattern seen in
{pct(hc['legit_drain_rate'])} of legitimate test transactions, so a single drain rule (C02) separates it almost perfectly.
That is why overall scores are near-perfect. The meaningful test of the model is the remaining
**{hc['test_frauds']:,} frauds ({pct(hc['share_of_test_fraud'])})** that do not follow that pattern:

| Band | Recall on hard cases |
|---|---|
| Step-up ({pct(config.FPR_BUDGET_STEP_UP)} FPR) | **{pct(hc['recall_at_step_up'])}** |
| Block ({pct(config.FPR_BUDGET_BLOCK)} FPR) | **{pct(hc['recall_at_block'])}** |

Thresholds (chosen on validation, applied unchanged to test):

| Band | FPR budget | Threshold | Test recall | Test FPR | Fraud value caught |
|---|---|---|---|---|---|
| Step-up | {pct(config.FPR_BUDGET_STEP_UP)} | {meta['thresholds']['step_up']:.4f} | {pct(g['at_step_up_budget']['recall'])} | {pct(g['at_step_up_budget']['fpr'])} | {pct(g['at_step_up_budget']['fraud_amount_recall'])} |
| Block | {pct(config.FPR_BUDGET_BLOCK)} | {meta['thresholds']['block']:.4f} | {pct(g['at_block_budget']['recall'])} | {pct(g['at_block_budget']['fpr'])} | {pct(g['at_block_budget']['fraud_amount_recall'])} |

## Full decision engine (model + RBI-mapped rules), test period

* Decisions: {e['decision_counts']}
* Fraud intercepted (step-up or block): **{pct(e['fraud_recall_any_intervention'])}**; blocked outright: {pct(e['fraud_recall_blocked'])}
* False-decline rate (legit blocked): **{pct(e['false_decline_rate'])}**; step-up friction on legit: {pct(e['step_up_friction_rate'])}
* Fraud value: total {e['fraud_amount_total']:,.0f}; blocked {e['fraud_amount_blocked']:,.0f}; challenged {e['fraud_amount_stepped_up']:,.0f}; **allowed (loss) {e['fraud_amount_allowed']:,.0f}**

Per-control results: `reports/control_effectiveness.csv`. Feature importance: `reports/fraud_feature_importance.csv`.

## Limitations

* PaySim is simulated, and its fraud is concentrated in a few mechanical patterns (e.g. TRANSFER/CASH_OUT
  draining the full balance), so even pre-transaction scores are higher than real-world fraud models achieve.
* Rule velocity checks rarely fire on PaySim because customer IDs seldom repeat; they matter in live traffic.
* Thresholds should be re-tuned on recent data and monitored for drift (score distribution, FPR, recall).
"""
    (config.REPORTS / "fraud_model_card.md").write_text(card, encoding="utf-8")
    print(f"[fraud] reports written to {config.REPORTS}")


def run() -> None:
    df = pd.read_parquet(config.PAYSIM_MASKED)
    source = json.loads(config.PAYSIM_META.read_text())["source"] if config.PAYSIM_META.exists() else "unknown"
    write_reports(train(df), source)
