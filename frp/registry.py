"""MLflow experiment tracking and model registry.

  python -m frp.registry status                       # registered versions and which one is production
  python -m frp.registry promote --version 3 --reason "manual rollback"

Each training run logs parameters, metrics, report files and plots, the decision config (thresholds,
features, mule watchlist) and the LightGBM model, then registers the model. The API loads the
version carrying the `production` alias. Every promotion is written to the audit trail.
Secrets (FRP_PII_SALT) are never logged.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.lightgbm
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from . import config
from .audit import AuditTrail


@dataclass
class ModelBundle:
    """Everything the scorer needs, loaded from one registered model version."""
    model: object
    thresholds: dict
    fpr_budgets: dict
    features: list
    watchlist: set
    model_name: str
    registry_version: str
    run_id: str
    model_sha: str
    train_window: dict | None = None     # {"first_step", "last_step"}; None for models trained by train_fraud

    @property
    def model_version(self) -> str:
        return f"{self.model_name}/{self.registry_version}"


def check_server(uri: str = config.MLFLOW_TRACKING_URI) -> None:
    """Fail fast (before a long training run) if an HTTP tracking server isn't reachable."""
    if not uri.startswith("http"):
        return
    try:
        urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=5)
    except Exception as e:
        raise SystemExit(f"MLflow server not reachable at {uri} ({e}). Start it with: docker compose up -d mlflow")


def flat_metrics(m: dict) -> dict[str, float]:
    """Headline metrics for MLflow (full detail is in the logged model_eval.json)."""
    out = {}
    for prefix, r in [("lgbm", m["models"]["LightGBM (production)"]), ("hgb", m["models"]["HistGradientBoosting"]),
                      ("logreg", m["models"]["Logistic regression"]),
                      ("ablation_no_drain", m["ablations"]["No drain features"]),
                      ("ablation_no_origin", m["ablations"]["No drain features, no origin balance"])]:
        out[f"{prefix}_test_pr_auc"] = r["pr_auc"]
        for band, key in (("step_up", "at_step_up_budget"), ("block", "at_block_budget")):
            out[f"{prefix}_test_{band}_precision"] = r[key]["precision"]
            out[f"{prefix}_test_{band}_recall"] = r[key]["recall"]
            out[f"{prefix}_test_{band}_fpr"] = r[key]["fpr"]
        out[f"{prefix}_hard_block_recall"] = r["hard_subset"]["at_block_budget"]["recall"]
    e = m["decision_engine"]
    out |= {"engine_false_decline_rate": e["false_decline_rate"], "engine_step_up_friction": e["step_up_friction_rate"],
            "engine_fraud_recall_any": e["fraud_recall_any_intervention"],
            "scoring_latency_p50_ms": m["scoring_latency_ms"]["p50"],
            "scoring_latency_p95_ms": m["scoring_latency_ms"]["p95"]}
    return {k: float(v) for k, v in out.items() if v is not None}


def log_training_run(result: dict, source: str, tracking_uri: str = config.MLFLOW_TRACKING_URI,
                     reports_dir: Path | None = config.REPORTS, experiment: str = config.MLFLOW_EXPERIMENT,
                     model_name: str = config.MODEL_NAME) -> str:
    """Log one training run and register its model. Returns the new registry version."""
    meta = result["meta"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"lgbm-{meta['model_version']}") as run:
        mlflow.set_tags({"data_source": source, "model_sha": meta["model_version"]})
        mlflow.log_params({**{f"lgbm_{k}": v for k, v in config.LGBM_PARAMS.items()},
                           "scale_pos_weight": meta["scale_pos_weight"], "best_iteration": meta["best_iteration"],
                           "fpr_budget_step_up": meta["fpr_budgets"]["step_up"],
                           "fpr_budget_block": meta["fpr_budgets"]["block"],
                           "n_features": len(meta["features"]), **{f"rows_{k}": v for k, v in meta["split"].items()}})
        mlflow.log_metrics(flat_metrics(meta["metrics"]))
        if reports_dir is not None:
            for name in ("model_eval.md", "model_eval.json", "hard_case_breakdown.md", "control_effectiveness.csv"):
                if (Path(reports_dir) / name).exists():
                    mlflow.log_artifact(str(Path(reports_dir) / name), artifact_path="reports")
            if (Path(reports_dir) / "figures").exists():
                mlflow.log_artifacts(str(Path(reports_dir) / "figures"), artifact_path="reports/figures")
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {k: meta[k] for k in ("thresholds", "fpr_budgets", "features", "model_version", "trained_at_utc",
                                        "train_window") if k in meta}
            (Path(tmp) / "decision_config.json").write_text(json.dumps(cfg, indent=2, default=float))
            (Path(tmp) / "mule_watchlist.json").write_text(json.dumps(sorted(result["watchlist"])))
            mlflow.log_artifacts(tmp, artifact_path="decision_config")
        info = mlflow.lightgbm.log_model(result["model"], name="model", registered_model_name=model_name)
        version = str(info.registered_model_version)
        print(f"[mlflow] run {run.info.run_id} logged; registered {model_name} version {version}")
    return version


def production_version(tracking_uri: str = config.MLFLOW_TRACKING_URI, model_name: str = config.MODEL_NAME):
    try:
        return MlflowClient(tracking_uri).get_model_version_by_alias(model_name, config.PROD_ALIAS)
    except MlflowException:
        return None


def promote(version: str, reason: str, tracking_uri: str = config.MLFLOW_TRACKING_URI,
            model_name: str = config.MODEL_NAME, audit: AuditTrail | None = None) -> dict:
    """Point the production alias at `version` and write the decision to the audit trail."""
    client = MlflowClient(tracking_uri)
    previous = production_version(tracking_uri, model_name)
    client.set_registered_model_alias(model_name, config.PROD_ALIAS, str(version))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    client.set_model_version_tag(model_name, str(version), "promoted_at_utc", now)
    event = {"model_name": model_name, "promoted_version": str(version),
             "previous_version": str(previous.version) if previous else None, "reason": reason, "at_utc": now}
    (audit or AuditTrail(config.AUDIT_DB)).append("model_promotion", event)
    print(f"[mlflow] {model_name} version {version} is now '{config.PROD_ALIAS}' ({reason})")
    return event


def load_bundle(tracking_uri: str = config.MLFLOW_TRACKING_URI, model_name: str = config.MODEL_NAME,
                alias: str = config.PROD_ALIAS, version: str | None = None) -> ModelBundle:
    """Load the version carrying `alias` (default: production), or a specific `version`."""
    client = MlflowClient(tracking_uri)
    mv = client.get_model_version(model_name, str(version)) if version else client.get_model_version_by_alias(model_name, alias)
    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.lightgbm.load_model(f"models:/{model_name}/{mv.version}")   # pinned: alias can't move mid-load
    cfg_dir = Path(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="decision_config",
                                                       tracking_uri=tracking_uri))
    cfg = json.loads((cfg_dir / "decision_config.json").read_text())
    return ModelBundle(model=model, thresholds=cfg["thresholds"], fpr_budgets=cfg["fpr_budgets"],
                       features=cfg["features"], watchlist=set(json.loads((cfg_dir / "mule_watchlist.json").read_text())),
                       model_name=model_name, registry_version=str(mv.version), run_id=mv.run_id,
                       model_sha=cfg["model_version"], train_window=cfg.get("train_window"))


def log_candidate(model, decision_config: dict, watchlist: set, params: dict, metrics: dict, tags: dict,
                  artifact_files: list | None = None, tracking_uri: str = config.MLFLOW_TRACKING_URI,
                  experiment: str = config.MLFLOW_EXPERIMENT, model_name: str = config.MODEL_NAME) -> tuple[str, str]:
    """Log a retrained model (frp.monitor) and register it as a candidate. Returns (version, run_id).
    Production is not changed here; the promotion rule decides that."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"retrain-{decision_config['model_version']}") as run:
        mlflow.set_tags({**tags, "model_sha": decision_config["model_version"]})
        mlflow.log_params({**{f"lgbm_{k}": v for k, v in config.LGBM_PARAMS.items()}, **params})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        for f in artifact_files or []:
            mlflow.log_artifact(str(f), artifact_path="drift")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "decision_config.json").write_text(json.dumps(decision_config, indent=2, default=float))
            (Path(tmp) / "mule_watchlist.json").write_text(json.dumps(sorted(watchlist)))
            mlflow.log_artifacts(tmp, artifact_path="decision_config")
        info = mlflow.lightgbm.log_model(model, name="model", registered_model_name=model_name)
        version = str(info.registered_model_version)
        print(f"[mlflow] retrain run {run.info.run_id} logged; registered {model_name} version {version} (candidate)")
    return version, run.info.run_id


def tag_version(version: str, tags: dict, tracking_uri: str = config.MLFLOW_TRACKING_URI,
                model_name: str = config.MODEL_NAME) -> None:
    client = MlflowClient(tracking_uri)
    for k, v in tags.items():
        client.set_model_version_tag(model_name, str(version), k, str(v))


def run_param(run_id: str, name: str, tracking_uri: str = config.MLFLOW_TRACKING_URI) -> str | None:
    return MlflowClient(tracking_uri).get_run(run_id).data.params.get(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("promote")
    p.add_argument("--version", required=True)
    p.add_argument("--reason", required=True)
    a = ap.parse_args()
    check_server()
    if a.cmd == "promote":
        promote(a.version, a.reason)
        return
    prod = production_version()
    for mv in MlflowClient(config.MLFLOW_TRACKING_URI).search_model_versions(f"name='{config.MODEL_NAME}'"):
        flag = "  <- production" if prod and str(mv.version) == str(prod.version) else ""
        print(f"{config.MODEL_NAME} v{mv.version}  run {mv.run_id}{flag}")


if __name__ == "__main__":
    main()
