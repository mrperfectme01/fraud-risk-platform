import numpy as np
import pandas as pd

from frp import config
from frp.controls import decide
from frp.train_fraud import threshold_at_fpr


def test_threshold_respects_fpr_budget():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(10_000), np.ones(100)].astype(int)
    s = np.r_[rng.random(10_000), rng.random(100) + 0.5]
    t = threshold_at_fpr(y, s, 0.01)
    assert ((s > t) & (y == 0)).sum() <= 100


def test_model_meets_budget_and_beats_chance(trained_model_dir):
    _, result = trained_model_dir
    m = result["meta"]["metrics"]["gbm"]
    assert m["roc_auc"] > 0.9
    assert m["at_step_up_budget"]["fpr"] <= config.FPR_BUDGET_STEP_UP * 2   # val-chosen, test-checked


def test_rules_fire():
    df = pd.DataFrame([{"type": "TRANSFER", "amount": 1000.0, "oldbalanceOrg": 1000.0, "newbalanceOrig": 0.0,
                        "nameDest": "Cabc", "hour_txn_count": 12, "day_cum_amount": 1000.0}])
    decisions, reasons, _ = decide(df, np.array([0.0]), 0.5, 0.9, watchlist=set())
    assert decisions[0] == "block"                        # hard velocity
    assert set(reasons[0].split(";")) == {"C02", "C03", "C04"}


def _txn(**kw):
    t = {"step": 400, "type": "PAYMENT", "amount": 500.0, "nameOrig": "C100000001", "oldbalanceOrg": 10_000.0,
         "newbalanceOrig": 9_500.0, "nameDest": "M200000002", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
    return t | kw


def test_api_end_to_end(registry, tmp_path):
    from fastapi.testclient import TestClient

    from frp.api import create_app
    client = TestClient(create_app(tracking_uri=registry["uri"], audit_db=tmp_path / "audit.db"))

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["model_sha"] == registry["result"]["meta"]["model_version"]
    ok = client.post("/v1/score", json=_txn()).json()
    assert ok["decision"] == "allow" and ok["audit"]["seq"] == 1
    assert "C100000001" not in str(ok)                    # raw ID never echoed

    drain = client.post("/v1/score", json=_txn(type="TRANSFER", amount=181_000.0, oldbalanceOrg=181_000.0,
                                               newbalanceOrig=0.0, nameDest="C300000003")).json()
    assert drain["decision"] in ("step_up", "block")

    for i in range(11):                                   # velocity -> block
        r = client.post("/v1/score", json=_txn(nameOrig="C999", transaction_id=f"v{i}")).json()
    assert r["decision"] == "block" and any(x["control_id"] == "C04" for x in r["reasons"])

    bad = client.post("/v1/score", json=_txn(type="BITCOIN", amount=-5))
    assert bad.status_code == 400

    v = client.get("/v1/audit/verify").json()
    assert v["valid"] and v["entries"] == 13
    assert len(client.get("/v1/controls").json()) >= 8
