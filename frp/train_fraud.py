"""Train the fraud-risk model (LightGBM), compare it with baselines, and tune decision thresholds
to false-positive budgets.

Design:
  * Out-of-time split on `step` (70% train / 15% validation / 15% test): the model always scores
    a later period than it was trained on. Features use only information known at authorisation.
  * Class imbalance: scale_pos_weight candidates from config.IMBALANCE_CANDIDATES are compared on
    validation; the one with the best recall at the block budget is used (ties: higher PR-AUC on
    the validation hard cases, then overall PR-AUC, then the smaller weight).
  * Thresholds are chosen on validation so at most FPR_BUDGET_STEP_UP of legit transactions are
    challenged and at most FPR_BUDGET_BLOCK are blocked, then applied unchanged to the test period.
  * Comparisons: HistGradientBoosting, logistic regression, a leaky post-payment benchmark, and two
    ablations without the full-balance-drain giveaway (see features.py).
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import config
from .controls import decide, effectiveness
from .features import (ALL_FEATURES, FEATURES, FEATURES_NO_DRAIN, FEATURES_NO_ORIGIN_BALANCE,
                       add_behavioural_state, build_features, drained_mask)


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
    fn = int((~flagged & (y == 1)).sum())
    tn = int((~flagged & (y == 0)).sum())
    return {"recall": tp / max(tp + fn, 1), "fpr": fp / max(fp + tn, 1), "precision": tp / max(tp + fp, 1),
            "fraud_amount_recall": float(amount[flagged & (y == 1)].sum() / max(amount[y == 1].sum(), 1e-9)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def resolve_weight(name: str, y: np.ndarray) -> float:
    ratio = float((y == 0).sum()) / max(int(y.sum()), 1)
    return {"1": 1.0, "sqrt": float(np.sqrt(ratio)), "ratio": ratio}[name]


def fit_lgbm(Xtr, ytr, Xva, yva, scale_pos_weight: float) -> lgb.LGBMClassifier:
    """Early stopping on validation log-loss, weighted like the training objective. Ranking metrics
    such as PR-AUC saturate on PaySim validation after the first tree, so they can't drive it."""
    m = lgb.LGBMClassifier(**config.LGBM_PARAMS, scale_pos_weight=scale_pos_weight)
    m.fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), eval_sample_weight=[np.where(yva == 1, scale_pos_weight, 1.0)],
          eval_metric="binary_logloss",
          callbacks=[lgb.early_stopping(config.LGBM_EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False)])
    return m


def _log1p_signed(X):
    return np.sign(X) * np.log1p(np.abs(X))


def evaluate(s_va, s_te, yva, yte, amt_te, hard_te) -> dict:
    """Thresholds from validation; metrics on test, overall and on the hard subset
    (all legit + frauds that do not drain the full balance)."""
    t_step = threshold_at_fpr(yva, s_va, config.FPR_BUDGET_STEP_UP)
    t_block = threshold_at_fpr(yva, s_va, config.FPR_BUDGET_BLOCK)
    sub = (yte == 0) | hard_te
    ys, ss, am = yte[sub], s_te[sub], amt_te[sub]
    return {
        "thresholds": {"step_up": t_step, "block": t_block},
        "val_pr_auc": average_precision_score(yva, s_va),
        "roc_auc": roc_auc_score(yte, s_te), "pr_auc": average_precision_score(yte, s_te),
        "at_step_up_budget": rates_at(yte, s_te > t_step, amt_te),
        "at_block_budget": rates_at(yte, s_te > t_block, amt_te),
        "hard_subset": {"frauds": int(ys.sum()), "pr_auc": average_precision_score(ys, ss) if ys.sum() else None,
                        "at_step_up_budget": rates_at(ys, ss > t_step, am),
                        "at_block_budget": rates_at(ys, ss > t_block, am)},
    }


def engine_metrics(decisions: np.ndarray, y: np.ndarray, amt: np.ndarray, hard: np.ndarray) -> dict:
    legit, fraud = y == 0, y == 1
    return {
        "decision_counts": {k: int(v) for k, v in pd.Series(decisions).value_counts().items()},
        "fraud_recall_any_intervention": float(((decisions != "allow") & fraud).sum() / max(fraud.sum(), 1)),
        "fraud_recall_blocked": float(((decisions == "block") & fraud).sum() / max(fraud.sum(), 1)),
        "hard_recall_any_intervention": float(((decisions != "allow") & hard).sum() / max(hard.sum(), 1)),
        "false_decline_rate": float(((decisions == "block") & legit).sum() / max(legit.sum(), 1)),
        "step_up_friction_rate": float(((decisions == "step_up") & legit).sum() / max(legit.sum(), 1)),
        "fraud_amount_total": float(amt[fraud].sum()),
        "fraud_amount_blocked": float(amt[(decisions == "block") & fraud].sum()),
        "fraud_amount_stepped_up": float(amt[(decisions == "step_up") & fraud].sum()),
        "fraud_amount_allowed": float(amt[(decisions == "allow") & fraud].sum()),
    }


def p95_latency_ms(model, X: pd.DataFrame, n: int = 300) -> dict:
    """Single-row predict_proba latency, the way the API calls the model."""
    rows = X.sample(min(n, len(X)), random_state=config.RANDOM_STATE)
    for i in range(20):                                   # warm-up
        model.predict_proba(rows.iloc[[i % len(rows)]])
    t = []
    for i in range(len(rows)):
        t0 = time.perf_counter()
        model.predict_proba(rows.iloc[[i]])
        t.append((time.perf_counter() - t0) * 1000)
    return {"p50": float(np.percentile(t, 50)), "p95": float(np.percentile(t, 95)), "n": len(t)}


def train(df: pd.DataFrame, model_dir: Path = config.MODEL_DIR, baseline_max_rows: int = 1_000_000,
          verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    tr, va, te = time_split(df)
    ytr, yva, yte = (s["isFraud"].to_numpy() for s in (tr, va, te))
    Atr, Ava, Ate = (build_features(s, ALL_FEATURES) for s in (tr, va, te))
    amt_te = te["amount"].to_numpy(float)
    hard_te = (yte == 1) & ~drained_mask(te)
    hard_va = (yva == 1) & ~drained_mask(va)
    split = {name: {"rows": len(s), "frauds": int(y.sum()), "fraud_rate": float(y.mean()),
                    "first_step": int(s["step"].min()), "last_step": int(s["step"].max())}
             for name, s, y in (("train", tr, ytr), ("validation", va, yva), ("test", te, yte))}
    log(f"[fraud] train {len(tr):,} ({ytr.sum():,} fraud) | val {len(va):,} ({yva.sum():,}) | "
        f"test {len(te):,} ({yte.sum():,}; {hard_te.sum():,} hard)")
    ev = lambda m, cols: evaluate(m.predict_proba(Ava[cols])[:, 1], m.predict_proba(Ate[cols])[:, 1],  # noqa: E731
                                  yva, yte, amt_te, hard_te)

    # 1) class-imbalance choice on validation
    imbalance, fitted = [], {}
    for cand in config.IMBALANCE_CANDIDATES:
        w = resolve_weight(cand, ytr)
        t0 = time.time()
        m = fit_lgbm(Atr[FEATURES], ytr, Ava[FEATURES], yva, w)
        s_va = m.predict_proba(Ava[FEATURES])[:, 1]
        t_block = threshold_at_fpr(yva, s_va, config.FPR_BUDGET_BLOCK)
        sub = (yva == 0) | hard_va
        row = {"candidate": cand, "scale_pos_weight": w, "best_iteration": int(m.best_iteration_ or m.n_estimators),
               "val_pr_auc": average_precision_score(yva, s_va),
               "val_hard_pr_auc": average_precision_score(yva[sub], s_va[sub]) if hard_va.any() else 0.0,
               "val_hard_frauds": int(hard_va.sum()),
               "val_recall_at_block": float((s_va[yva == 1] > t_block).mean()), "fit_seconds": time.time() - t0}
        imbalance.append(row)
        fitted[cand] = m
        log(f"[fraud] LightGBM scale_pos_weight={cand} ({w:.1f}): val recall@block {row['val_recall_at_block']:.4f}, "
            f"val PR-AUC {row['val_pr_auc']:.4f}, val hard PR-AUC {row['val_hard_pr_auc']:.4f}, {row['best_iteration']} trees, {row['fit_seconds']:.0f}s")
    best = sorted(imbalance, key=lambda r: (-r["val_recall_at_block"], -r["val_hard_pr_auc"], -r["val_pr_auc"],
                                             r["scale_pos_weight"]))[0]
    model, w_best = fitted[best["candidate"]], best["scale_pos_weight"]
    log(f"[fraud] chosen scale_pos_weight={best['candidate']}")

    # 2) comparison models
    models = {"LightGBM (production)": ev(model, FEATURES)}
    hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0,
                                         early_stopping=True, validation_fraction=0.1, n_iter_no_change=25,
                                         random_state=config.RANDOM_STATE).fit(Atr[FEATURES], ytr)
    models["HistGradientBoosting"] = ev(hgb, FEATURES)
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = np.arange(len(Atr))
    if len(idx) > baseline_max_rows:   # keep every fraud, subsample legit
        idx = np.concatenate([np.flatnonzero(ytr == 1),
                              rng.choice(np.flatnonzero(ytr == 0), baseline_max_rows, replace=False)])
    lr = make_pipeline(FunctionTransformer(_log1p_signed), StandardScaler(),
                       LogisticRegression(max_iter=2000, class_weight="balanced"))
    lr.fit(Atr[FEATURES].iloc[idx].to_numpy(float), ytr[idx])
    models["Logistic regression"] = evaluate(lr.predict_proba(Ava[FEATURES].to_numpy(float))[:, 1],
                                             lr.predict_proba(Ate[FEATURES].to_numpy(float))[:, 1],
                                             yva, yte, amt_te, hard_te)
    leaky = fit_lgbm(Atr[ALL_FEATURES], ytr, Ava[ALL_FEATURES], yva, w_best)
    models["Benchmark: + post-payment balances (not deployable)"] = ev(leaky, ALL_FEATURES)

    # 3) ablations without the drain giveaway
    ablations = {}
    for name, cols in (("No drain features", FEATURES_NO_DRAIN),
                       ("No drain features, no origin balance", FEATURES_NO_ORIGIN_BALANCE)):
        m = fit_lgbm(Atr[cols], ytr, Ava[cols], yva, w_best)
        ablations[name] = ev(m, cols) | {"features": cols}
        ablations[name]["_scores_te"] = m.predict_proba(Ate[cols])[:, 1]
        log(f"[fraud] ablation '{name}': test recall@block {ablations[name]['at_block_budget']['recall']:.4f}, "
            f"hard recall@block {ablations[name]['hard_subset']['at_block_budget']['recall']:.4f}")

    # 4) decision engine (model + rules) on test; ablation engine also switches off rule C02
    prod = models["LightGBM (production)"]
    s_te = model.predict_proba(Ate[FEATURES])[:, 1]
    watchlist = set(tr.loc[tr["isFraud"] == 1, "nameDest"].astype(str))
    te_state = add_behavioural_state(te)
    decisions, reasons, hits = decide(te_state, s_te, prod["thresholds"]["step_up"], prod["thresholds"]["block"],
                                      watchlist)
    engine = engine_metrics(decisions, yte, amt_te, hard_te)
    abl = ablations["No drain features"]
    abl_dec, _, _ = decide(te_state, abl.pop("_scores_te"), abl["thresholds"]["step_up"], abl["thresholds"]["block"],
                           watchlist, disabled=frozenset({"C02"}))
    ablations["No drain features, no origin balance"].pop("_scores_te")
    abl["decision_engine_without_C02"] = engine_metrics(abl_dec, yte, amt_te, hard_te)

    importance = (pd.DataFrame({"feature": FEATURES,
                                "gain": model.booster_.feature_importance(importance_type="gain")})
                  .assign(gain_share=lambda d: d["gain"] / d["gain"].sum())
                  .sort_values("gain", ascending=False).reset_index(drop=True))
    latency = p95_latency_ms(model, Ate[FEATURES])

    joblib.dump(model, model_dir / "fraud_model.joblib")
    version = hashlib.sha256((model_dir / "fraud_model.joblib").read_bytes()).hexdigest()[:12]
    metrics = {
        "gbm": {k: prod[k] for k in ("roc_auc", "pr_auc", "at_step_up_budget", "at_block_budget")},
        "logreg_baseline": models["Logistic regression"],
        "hard_cases": {"test_frauds": int(hard_te.sum()), "share_of_test_fraud": float(hard_te.sum() / max(yte.sum(), 1)),
                       "recall_at_step_up": prod["hard_subset"]["at_step_up_budget"]["recall"],
                       "recall_at_block": prod["hard_subset"]["at_block_budget"]["recall"],
                       "legit_drain_rate": float(drained_mask(te)[yte == 0].mean())},
        "decision_engine": engine, "models": models, "ablations": ablations, "imbalance": imbalance,
        "chosen_imbalance": best, "scoring_latency_ms": latency, "split": split,
    }
    meta = {"model_version": version, "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "algorithm": "LGBMClassifier", "features": FEATURES, "scale_pos_weight": w_best,
            "best_iteration": best["best_iteration"], "thresholds": prod["thresholds"],
            "fpr_budgets": {"step_up": config.FPR_BUDGET_STEP_UP, "block": config.FPR_BUDGET_BLOCK},
            "split": {"train_rows": len(tr), "val_rows": len(va), "test_rows": len(te),
                      "test_first_step": int(te["step"].min())},
            "train_window": {"first_step": int(tr["step"].min()), "last_step": int(tr["step"].max())},
            "metrics": metrics}
    (model_dir / "fraud_model_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    (model_dir / "mule_watchlist.json").write_text(json.dumps(sorted(watchlist)))

    scored = te[["step", "type", "amount", "nameOrig", "nameDest", "isFraud"]].copy()
    scored["risk_score"], scored["decision"], scored["reasons"] = s_te, decisions, reasons
    log(f"[fraud] LightGBM test PR-AUC {prod['pr_auc']:.4f} | recall@1% {prod['at_step_up_budget']['recall']:.4f} | "
        f"recall@0.1% {prod['at_block_budget']['recall']:.4f} | hard recall@0.1% "
        f"{prod['hard_subset']['at_block_budget']['recall']:.4f} (n={int(hard_te.sum())}) | "
        f"p95 scoring {latency['p95']:.2f} ms")
    return {"meta": meta, "model": model, "watchlist": watchlist, "scored_test": scored, "controls": effectiveness(hits, yte, amt_te), "importance": importance,
            "scores_te": s_te, "y_te": yte, "hard_te": hard_te,
            "curves": {"LightGBM (production)": s_te, "HistGradientBoosting": hgb.predict_proba(Ate[FEATURES])[:, 1],
                       "Logistic regression": lr.predict_proba(Ate[FEATURES].to_numpy(float))[:, 1]}}


def run(log_to_mlflow: bool = True) -> str | None:
    """Train, write reports, then log and register the model in MLflow. The first registered model
    becomes production; later ones stay candidates until promoted (Phase 4 automates that)."""
    from . import hard_cases, registry
    from .model_eval import write_reports
    if log_to_mlflow:
        registry.check_server()
    df = pd.read_parquet(config.PAYSIM_MASKED)
    source = json.loads(config.PAYSIM_META.read_text())["source"] if config.PAYSIM_META.exists() else "unknown"
    result = train(df)
    write_reports(result, source, df)
    hard_cases.run()
    if not log_to_mlflow:
        return None
    version = registry.log_training_run(result, source)
    if registry.production_version() is None:
        registry.promote(version, "first registered model")
    else:
        print(f"[mlflow] version {version} registered as a candidate; production is unchanged")
    return version
