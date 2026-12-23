"""Phase 2: MLflow registry, production alias loading, fail-closed key check, model version in the audit trail."""
import json
import sqlite3
from pathlib import Path

import mlflow
import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

from frp import config
from frp import registry as reg
from frp.privacy import require_salt

from .conftest import TEST_SALT

TXN = {"step": 400, "type": "PAYMENT", "amount": 500.0, "nameOrig": "C100000001", "oldbalanceOrg": 10_000.0,
       "nameDest": "M200000002", "oldbalanceDest": 0.0}


@pytest.mark.parametrize("bad", ["", config.DEV_SALT, "too-short"])
def test_service_refuses_to_start_without_a_proper_key(monkeypatch, bad, registry):
    from frp.api import create_app
    monkeypatch.setattr(config, "PII_SALT", bad)
    with pytest.raises(RuntimeError, match="FRP_PII_SALT"):
        require_salt()
    with pytest.raises(RuntimeError):
        create_app(tracking_uri=registry["uri"])


def test_training_run_is_logged_without_secrets(registry):
    client = MlflowClient(registry["uri"])
    mv = client.get_model_version(config.MODEL_NAME, registry["version"])
    run = client.get_run(mv.run_id)
    assert run.data.params["scale_pos_weight"] and "lgbm_test_block_recall" in run.data.metrics
    assert "scoring_latency_p95_ms" in run.data.metrics
    cfg_dir = Path(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="decision_config",
                                                       tracking_uri=registry["uri"]))
    logged = json.dumps([run.data.params, run.data.tags, list(run.data.metrics)]) + "".join(
        f.read_text() for f in cfg_dir.iterdir())
    assert TEST_SALT not in logged and "FRP_PII_SALT" not in logged


def test_bundle_is_the_production_version(registry):
    b = reg.load_bundle(registry["uri"])
    assert b.registry_version == registry["version"]
    assert b.thresholds == pytest.approx(registry["result"]["meta"]["thresholds"])
    assert b.features == registry["result"]["meta"]["features"]
    assert b.model.predict_proba  # a usable LightGBM model


def test_promotion_is_audited(registry):
    trail = registry["promo_audit"]
    assert trail.verify()["valid"]
    con = sqlite3.connect(trail.path)
    rows = con.execute("SELECT payload FROM audit_log WHERE event_type='model_promotion'").fetchall()
    con.close()
    assert any(json.loads(r[0])["promoted_version"] == registry["version"] for r in rows)


def test_audit_records_carry_the_registry_version(registry, tmp_path):
    from frp.api import create_app
    client = TestClient(create_app(tracking_uri=registry["uri"], audit_db=tmp_path / "a.db"))
    r = client.post("/v1/score", json=TXN).json()
    assert r["model_version"] == f"{config.MODEL_NAME}/{registry['version']}"
    payload = json.loads(sqlite3.connect(tmp_path / "a.db").execute("SELECT payload FROM audit_log").fetchone()[0])
    assert payload["model_version"] == r["model_version"] and payload["model_run_id"]
    assert client.post("/v1/score", content=b"not json", headers={"content-type": "application/json"}).status_code == 400


def test_promoting_another_version_changes_what_is_served_and_rollback(registry, tmp_path):
    from frp.api import create_app
    from frp.audit import AuditTrail
    uri, first = registry["uri"], registry["version"]
    second = reg.log_training_run(registry["result"], "synthetic test data", tracking_uri=uri, reports_dir=None,
                                  experiment="test-exp")
    audit = AuditTrail(tmp_path / "promo.db")
    try:
        reg.promote(second, "test: new candidate", tracking_uri=uri, audit=audit)
        assert TestClient(create_app(tracking_uri=uri, audit_db=tmp_path / "a.db")).get("/health").json()[
            "model_version"].endswith(f"/{second}")
    finally:
        event = reg.promote(first, "test: rollback", tracking_uri=uri, audit=audit)
    assert event["previous_version"] == second
    assert str(reg.production_version(uri).version) == first
