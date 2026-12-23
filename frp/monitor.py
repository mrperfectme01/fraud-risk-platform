"""Drift monitoring and automated retraining: drift -> retrain -> promote, in one command.

  python -m frp.monitor                 # replay the later PaySim periods as production batches
  python -m frp.monitor --no-promote    # same, but never move the production alias

For each batch (default 72 simulated hours), Evidently compares the batch with the production model's
training data: data drift on every model feature and prediction drift on the model's log-odds. If the
share of drifted features reaches the threshold (or the prediction drifts), a challenger is retrained
on all labelled history before the batch and both models are scored on the batch (the newest period).
The challenger is promoted only if it has higher recall at the block FPR budget, no lower precision,
and a p95 single-row latency at most 20% worse. Every decision goes to the audit trail, MLflow
(version tags) and reports/drift/promotion_log.jsonl.
"""
from __future__ import annotations

import os

os.environ.setdefault("DO_NOT_TRACK", "1")                 # Evidently usage telemetry off
os.environ.setdefault("EVIDENTLY_DISABLE_TELEMETRY", "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from . import config, machine, registry  # noqa: E402
from .audit import AuditTrail  # noqa: E402
from .features import FEATURES, build_features  # noqa: E402
from .train_fraud import fit_lgbm, threshold_at_fpr, time_split  # noqa: E402

BINARY = ["orig_drained", "orig_zero_balance_pre", "dest_zero_balance_pre", "dest_is_merchant"] + \
         [f for f in FEATURES if f.startswith("type_")]
NUMERIC = [f for f in FEATURES if f not in BINARY]
PRED_COL = "risk_logodds"


# ---------------------------------------------------------------- drift

def batch_windows(df: pd.DataFrame, start_step: int, batch_steps: int) -> list[tuple[int, int]]:
    """Consecutive windows of `batch_steps`; a leftover shorter than half a window joins the previous one
    (a few hours of traffic is too small a sample to judge drift)."""
    last = int(df["step"].max())
    w = [(s, min(s + batch_steps - 1, last)) for s in range(start_step, last + 1, batch_steps)]
    if len(w) > 1 and w[-1][1] - w[-1][0] + 1 < batch_steps / 2:
        w[-2:] = [(w[-2][0], w[-1][1])]
    return w


def train_window(df: pd.DataFrame, bundle) -> dict:
    """Training window of a model: stored with retrained models; for the original model it is the
    train part of the out-of-time split used by train_fraud."""
    if bundle.train_window:
        return bundle.train_window
    tr = time_split(df)[0]
    return {"first_step": int(tr["step"].min()), "last_step": int(tr["step"].max())}


def _with_prediction(rows: pd.DataFrame, model) -> pd.DataFrame:
    X = build_features(rows, FEATURES)
    X[PRED_COL] = model.predict(X[FEATURES], raw_score=True)
    return X


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, model, html_path: Path,
                 share_threshold: float = config.DRIFT_SHARE_THRESHOLD) -> dict:
    """Evidently data drift (features) + prediction drift (log-odds). Methods are fixed, so 'drifted'
    always means distance >= threshold whatever the sample size."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift
    from evidently.presets import DataDriftPreset
    ref = _with_prediction(reference, model)
    cur = _with_prediction(current, model)
    definition = DataDefinition(numerical_columns=NUMERIC + [PRED_COL], categorical_columns=BINARY)
    report = Report([
        DataDriftPreset(columns=FEATURES, num_method="wasserstein", cat_method="jensenshannon",
                        threshold=config.DRIFT_DISTANCE_THRESHOLD, drift_share=share_threshold),
        ValueDrift(column=PRED_COL, method="wasserstein", threshold=config.PREDICTION_DRIFT_THRESHOLD),
    ])
    snap = report.run(Dataset.from_pandas(cur, data_definition=definition),
                      Dataset.from_pandas(ref, data_definition=definition))
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snap.save_html(str(html_path))
    per_col, evidently_share = {}, None
    for m in snap.dict()["metrics"]:
        cfg = m["config"]
        if cfg["type"].endswith("ValueDrift"):
            per_col[cfg["column"]] = {"distance": float(m["value"]), "threshold": float(cfg["threshold"]),
                                      "method": cfg["method"]}
        elif cfg["type"].endswith("DriftedColumnsCount"):
            evidently_share = float(m["value"]["share"])
    drifted = [c for c in FEATURES if per_col[c]["distance"] >= per_col[c]["threshold"]]
    pred = per_col[PRED_COL]
    return {"reference_rows": len(ref), "current_rows": len(cur), "drifted_features": drifted,
            "drift_share": len(drifted) / len(FEATURES), "evidently_drift_share": evidently_share,
            "prediction_drift_distance": pred["distance"], "prediction_drift": pred["distance"] >= pred["threshold"],
            "columns": per_col, "html": html_path.name}


# ---------------------------------------------------------------- retrain and compare

def model_sha(model) -> str:
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()[:12]


def retrain(df: pd.DataFrame, before_step: int, scale_pos_weight: float) -> dict:
    """Challenger on all labelled history before `before_step`: last RETRAIN_VAL_FRAC of it (by time) is
    validation for early stopping and the FPR-budget thresholds, as in train_fraud."""
    hist = df[df["step"] < before_step].sort_values("step", kind="stable").reset_index(drop=True)
    i = int(len(hist) * (1 - config.RETRAIN_VAL_FRAC))
    tr, va = hist.iloc[:i], hist.iloc[i:]
    ytr, yva = tr["isFraud"].to_numpy(), va["isFraud"].to_numpy()
    Xtr, Xva = build_features(tr, FEATURES), build_features(va, FEATURES)
    t0 = time.time()
    model = fit_lgbm(Xtr, ytr, Xva, yva, scale_pos_weight)
    s_va = model.predict_proba(Xva)[:, 1]
    cfg = {"thresholds": {"step_up": threshold_at_fpr(yva, s_va, config.FPR_BUDGET_STEP_UP),
                          "block": threshold_at_fpr(yva, s_va, config.FPR_BUDGET_BLOCK)},
           "fpr_budgets": {"step_up": config.FPR_BUDGET_STEP_UP, "block": config.FPR_BUDGET_BLOCK},
           "features": FEATURES, "model_version": model_sha(model),
           "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "train_window": {"first_step": int(tr["step"].min()), "last_step": int(tr["step"].max())}}
    info = {"train_rows": len(tr), "train_frauds": int(ytr.sum()), "val_rows": len(va), "val_frauds": int(yva.sum()),
            "val_first_step": int(va["step"].min()), "val_last_step": int(va["step"].max()),
            "best_iteration": int(model.best_iteration_ or model.n_estimators), "fit_seconds": round(time.time() - t0, 1)}
    return {"model": model, "config": cfg, "watchlist": set(tr.loc[tr["isFraud"] == 1, "nameDest"].astype(str)),
            "info": info}


def metrics_at_budget(y: np.ndarray, s: np.ndarray, budget: float) -> dict:
    """Recall/precision with the threshold set on this period's own legit scores, so both models are
    compared at exactly the same false-positive rate."""
    t = threshold_at_fpr(y, s, budget)
    f = s > t
    tp, fp = int((f & (y == 1)).sum()), int((f & (y == 0)).sum())
    return {"recall": tp / max(int(y.sum()), 1), "precision": tp / max(tp + fp, 1),
            "fpr": fp / max(int((y == 0).sum()), 1), "tp": tp, "fp": fp, "frauds": int(y.sum())}


def paired_latency(m1, m2, X: pd.DataFrame, n: int = 300, seed: int = config.RANDOM_STATE) -> tuple[dict, dict]:
    """Single-row predict_proba latency for two models, interleaved in random order so machine noise
    hits both equally."""
    rows = X.sample(min(n, len(X)), random_state=seed)
    rng = np.random.default_rng(seed)
    for i in range(min(20, len(rows))):
        m1.predict_proba(rows.iloc[[i]]), m2.predict_proba(rows.iloc[[i]])
    t1, t2 = [], []
    for i in range(len(rows)):
        r = rows.iloc[[i]]
        for m, out in (((m1, t1), (m2, t2)) if rng.random() < 0.5 else ((m2, t2), (m1, t1))):
            t0 = time.perf_counter()
            m.predict_proba(r)
            out.append((time.perf_counter() - t0) * 1000)
    q = lambda t: {"p50": float(np.percentile(t, 50)), "p95": float(np.percentile(t, 95))}  # noqa: E731
    return q(t1), q(t2)


def compare(champion, challenger, newest: pd.DataFrame) -> dict:
    X = build_features(newest, FEATURES)
    y = newest["isFraud"].to_numpy()
    out = {}
    for name, model, thr in (("champion", champion.model, champion.thresholds),
                             ("challenger", challenger["model"], challenger["config"]["thresholds"])):
        s = model.predict_proba(X)[:, 1]
        legit = y == 0
        out[name] = {**metrics_at_budget(y, s, config.FPR_BUDGET_BLOCK),
                     "pr_auc": float(average_precision_score(y, s)) if y.sum() else None,
                     "deployed_threshold_recall": float((s[y == 1] > thr["block"]).mean()) if y.sum() else None,
                     "deployed_threshold_fpr": float((s[legit] > thr["block"]).mean()) if legit.any() else None}
    out["champion"]["latency_ms"], out["challenger"]["latency_ms"] = paired_latency(champion.model, challenger["model"], X)
    return out


def decide_promotion(champ: dict, chall: dict, max_latency_ratio: float = config.PROMOTION_MAX_LATENCY_RATIO,
                     min_recall_gain: float = config.PROMOTION_MIN_RECALL_GAIN) -> tuple[bool, list[str]]:
    """The agreed rule. Returns (promote, reasons) with one reason per check."""
    gain = chall["recall"] - champ["recall"]
    ratio = chall["latency_ms"]["p95"] / max(champ["latency_ms"]["p95"], 1e-9)
    checks = [
        (gain > min_recall_gain, f"recall at block budget {chall['recall']:.4f} vs {champ['recall']:.4f} "
                                 f"({'gain' if gain > min_recall_gain else 'no gain'} {gain:+.4f})"),
        (chall["precision"] >= champ["precision"] - 1e-12,
         f"precision {chall['precision']:.4f} vs {champ['precision']:.4f}"),
        (ratio <= max_latency_ratio, f"p95 latency ratio {ratio:.2f} (limit {max_latency_ratio:.2f})"),
    ]
    return all(ok for ok, _ in checks), [("PASS: " if ok else "FAIL: ") + msg for ok, msg in checks]


# ---------------------------------------------------------------- cycle

def run_cycle(df: pd.DataFrame | None = None, tracking_uri: str = config.MLFLOW_TRACKING_URI,
              model_name: str = config.MODEL_NAME, out_dir: Path = config.REPORTS / "drift",
              batch_steps: int = config.DRIFT_BATCH_STEPS, start_step: int | None = None,
              share_threshold: float = config.DRIFT_SHARE_THRESHOLD, promote: bool = True,
              audit: AuditTrail | None = None, max_batches: int | None = None,
              experiment: str = config.MLFLOW_EXPERIMENT) -> dict:
    registry.check_server(tracking_uri)
    if df is None:
        df = pd.read_parquet(config.PAYSIM_MASKED)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = audit or AuditTrail(config.AUDIT_DB)
    champion = registry.load_bundle(tracking_uri, model_name)
    start_version = champion.model_version
    spw = float(registry.run_param(champion.run_id, "scale_pos_weight", tracking_uri) or 1.0)
    if start_step is None:
        start_step = int(time_split(df)[2]["step"].min())    # the period after the original validation window
    windows = batch_windows(df, start_step, batch_steps)[:max_batches]
    print(f"[monitor] champion {champion.model_version}; {len(windows)} batches of {batch_steps} steps from step "
          f"{start_step}; retrain if drift share >= {share_threshold:.0%}"
          + (" or prediction drift" if config.RETRAIN_ON_PREDICTION_DRIFT else ""))
    batches, decisions = [], []
    cycle_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for k, (first, last) in enumerate(windows, 1):
        cur = df[(df["step"] >= first) & (df["step"] <= last)]
        if cur.empty:
            continue
        win = train_window(df, champion)
        ref_all = df[(df["step"] >= win["first_step"]) & (df["step"] <= win["last_step"])]
        ref = ref_all.sample(min(config.DRIFT_REFERENCE_ROWS, len(ref_all)), random_state=config.RANDOM_STATE)
        cur_s = cur.sample(min(config.DRIFT_CURRENT_MAX_ROWS, len(cur)), random_state=config.RANDOM_STATE)
        html = out_dir / f"batch_{k:02d}_steps_{first}-{last}.html"
        d = drift_report(ref, cur_s, champion.model, html, share_threshold)
        trigger = d["drift_share"] >= share_threshold or (config.RETRAIN_ON_PREDICTION_DRIFT and d["prediction_drift"])
        rec = {"batch": k, "first_step": first, "last_step": last, "rows": len(cur), "frauds": int(cur["isFraud"].sum()),
               "fraud_rate": float(cur["isFraud"].mean()), "champion": champion.model_version,
               "reference_window": win, **{key: d[key] for key in ("drifted_features", "drift_share",
                                                                    "evidently_drift_share", "prediction_drift",
                                                                    "prediction_drift_distance", "html",
                                                                    "reference_rows", "current_rows")},
               "retrain": bool(trigger)}
        print(f"[monitor] batch {k} steps {first}-{last}: {len(cur):,} rows, drift share {d['drift_share']:.0%} "
              f"({', '.join(d['drifted_features']) or 'none'}), prediction drift "
              f"{d['prediction_drift_distance']:.3f}{' -> retrain' if trigger else ''}")
        if trigger:
            cand = retrain(df, first, spw)
            comp = compare(champion, cand, cur)
            ok, why = decide_promotion(comp["champion"], comp["challenger"])
            action = "promoted" if ok and promote else ("would promote (--no-promote)" if ok else "rejected")
            c, h = comp["champion"], comp["challenger"]
            metrics = {**{f"challenger_{k_}": h[k_] for k_ in ("recall", "precision", "pr_auc")},
                       **{f"champion_{k_}": c[k_] for k_ in ("recall", "precision", "pr_auc")},
                       "challenger_latency_p95_ms": h["latency_ms"]["p95"], "champion_latency_p95_ms": c["latency_ms"]["p95"],
                       "drift_share": d["drift_share"], "prediction_drift_distance": d["prediction_drift_distance"]}
            version, run_id = registry.log_candidate(
                cand["model"], cand["config"], cand["watchlist"],
                params={"scale_pos_weight": spw, **cand["info"], "newest_period": f"{first}-{last}",
                        "drift_share_threshold": share_threshold},
                metrics=metrics, tags={"trigger": "drift", "newest_period": f"{first}-{last}",
                                       "champion_version": champion.model_version},
                artifact_files=[html], tracking_uri=tracking_uri, experiment=experiment, model_name=model_name)
            decision = {"cycle_id": cycle_id, "batch": k, "newest_period": f"{first}-{last}", "champion": champion.model_version,
                        "challenger": f"{model_name}/{version}", "challenger_run_id": run_id,
                        "challenger_sha": cand["config"]["model_version"], "decision": action, "checks": why,
                        "comparison": comp, "challenger_training": cand["info"], "drift_share": d["drift_share"],
                        "prediction_drift": d["prediction_drift"],
                        "at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            audit.append("promotion_decision", {k_: v for k_, v in decision.items() if k_ != "comparison"}
                         | {"challenger_recall": h["recall"], "champion_recall": c["recall"],
                            "challenger_precision": h["precision"], "champion_precision": c["precision"]})
            registry.tag_version(version, {"promotion_decision": action, "promotion_checks": " | ".join(why)},
                                 tracking_uri, model_name)
            with open(out_dir / "promotion_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(decision, default=float) + "\n")
            print(f"[monitor]   challenger v{version}: {action} | " + " | ".join(why))
            if ok and promote:
                registry.promote(version, f"drift retrain on batch {k} (steps {first}-{last}); " + "; ".join(why),
                                 tracking_uri, model_name, audit=audit)
                champion = registry.load_bundle(tracking_uri, model_name, version=version)
            rec["decision"] = action
            rec["challenger"] = f"{model_name}/{version}"
            decisions.append(decision)
        batches.append(rec)
    summary = {"cycle_id": cycle_id, "start_champion": start_version, "end_champion": champion.model_version, "batch_steps": batch_steps,
               "start_step": start_step, "share_threshold": share_threshold,
               "prediction_drift_threshold": config.PREDICTION_DRIFT_THRESHOLD,
               "retrain_on_prediction_drift": config.RETRAIN_ON_PREDICTION_DRIFT,
               "max_latency_ratio": config.PROMOTION_MAX_LATENCY_RATIO, "promote_enabled": promote,
               "batches": batches, "decisions": decisions, "machine": machine.describe(),
               "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out_dir / "cycle_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    write_summary_md(summary, out_dir)
    print(f"[monitor] done: {len(decisions)} retrains, "
          f"{sum(x['decision'] == 'promoted' for x in decisions)} promoted; production is {champion.model_version}")
    return summary


def write_summary_md(s: dict, out_dir: Path) -> None:
    L = ["# Drift monitoring and retraining cycle", "",
         "_Generated by `python -m frp.monitor`; don't edit by hand._", "",
         f"Later PaySim periods are replayed as production batches of {s['batch_steps']} simulated hours from step "
         f"{s['start_step']}. Each batch is compared with the production model's training window using Evidently: "
         f"data drift on the {len(FEATURES)} model features (Wasserstein for numeric, Jensen-Shannon for binary "
         f"features; a feature drifts at distance >= {config.DRIFT_DISTANCE_THRESHOLD}) and prediction drift on the "
         f"model's log-odds (Wasserstein, threshold {s['prediction_drift_threshold']}). A retrain is triggered when "
         f"at least {s['share_threshold']:.0%} of features drift"
         + (" or the prediction drifts." if s["retrain_on_prediction_drift"] else "."), "",
         f"Production at start: `{s['start_champion']}`; at end: `{s['end_champion']}`.", "",
         "## Batches", "",
         "| Batch | Steps | Rows | Fraud rate | Drifted features | Prediction drift (distance) | Action | Report |",
         "|---|---|---|---|---|---|---|---|"]
    for b in s["batches"]:
        action = b.get("decision", "no retrain") if b["retrain"] else "no retrain"
        L.append(f"| {b['batch']} | {b['first_step']}–{b['last_step']} | {b['rows']:,} | {b['fraud_rate']:.3%} | "
                 f"{len(b['drifted_features'])}/{len(FEATURES)} ({b['drift_share']:.0%}) | "
                 f"{'yes' if b['prediction_drift'] else 'no'} ({b['prediction_drift_distance']:.3f}) | {action} | "
                 f"[HTML]({b['html']}) |")
    sizes = [(out_dir / b["html"]).stat().st_size for b in s["batches"] if (out_dir / b["html"]).exists()]
    if sizes:
        L += ["", f"The Evidently HTML reports (about {np.mean(sizes) / 2**20:.1f} MB each) are written next to this file "
              "when the command runs; open them in a browser. Reports for batches that triggered a retrain are also "
              "attached to the challenger's MLflow run (`drift/`)."]
    L += ["", "## Promotion decisions", "",
          "Champion and challenger are compared on the batch itself (the newest labelled period), at the same "
          f"{config.FPR_BUDGET_BLOCK:.1%} false-positive rate on that batch. Rule: promote only if recall is higher, "
          f"precision is not lower and p95 single-row latency is at most {s['max_latency_ratio']:.0%} of the champion's "
          "(latencies measured interleaved on the same rows). At a fixed false-positive rate both models are allowed "
          "the same number of false positives on the batch, so precision can only differ when recall does.", ""]
    if not s["decisions"]:
        L.append("No batch crossed the drift threshold, so no challenger was trained.")
    else:
        L += ["| Batch | Challenger (trained on steps) | Recall champion → challenger | Precision champion → challenger | "
              "p95 ms champion → challenger | Decision |", "|---|---|---|---|---|---|"]
        for d in s["decisions"]:
            c, h, t = d["comparison"]["champion"], d["comparison"]["challenger"], d["challenger_training"]
            L.append(f"| {d['batch']} | `{d['challenger']}` (1–{t['val_last_step']}, {t['train_frauds'] + t['val_frauds']:,} "
                     f"frauds) | {c['recall']:.4f} → {h['recall']:.4f} | {c['precision']:.4f} → {h['precision']:.4f} | "
                     f"{c['latency_ms']['p95']:.2f} → {h['latency_ms']['p95']:.2f} | **{d['decision']}** |")
        L += ["", "Checks per decision:", ""]
        for d in s["decisions"]:
            L.append(f"* Batch {d['batch']} (`{d['challenger']}`): " + "; ".join(d["checks"]))
    L += ["", f"Every decision is also written to the audit trail (`promotion_decision`; promotions additionally as "
          f"`model_promotion`), tagged on the MLflow model version, and appended to `promotion_log.jsonl` (this run: "
          f"cycle `{s['cycle_id']}`; the log keeps earlier runs too).", "",
          f"Machine: {machine.one_line(s['machine'])}.", ""]
    (out_dir / "drift_summary.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batch-steps", type=int, default=config.DRIFT_BATCH_STEPS)
    ap.add_argument("--start-step", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=config.DRIFT_SHARE_THRESHOLD, help="drift share that triggers a retrain")
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--no-promote", action="store_true", help="log decisions but never move production")
    a = ap.parse_args()
    run_cycle(batch_steps=a.batch_steps, start_step=a.start_step, share_threshold=a.threshold,
              promote=not a.no_promote, max_batches=a.max_batches)


if __name__ == "__main__":
    main()
