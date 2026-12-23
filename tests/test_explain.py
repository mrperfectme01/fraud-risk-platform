import json
import sqlite3

import numpy as np
import pytest

from frp import registry as reg
from frp.explain import FEATURE_TEXT, ReasonExplainer, run
from frp.features import FEATURES, build_features


@pytest.fixture(scope="module")
def bundle(registry):
    return reg.load_bundle(tracking_uri=registry["uri"])


def test_every_feature_has_readable_text():
    assert set(FEATURES) <= set(FEATURE_TEXT)


def test_shap_values_add_up_and_top_reasons_are_ordered(bundle, synthetic_df):
    X = build_features(synthetic_df.sample(300, random_state=0), bundle.features)
    e = ReasonExplainer(bundle.model, bundle.features)
    sv = e.shap_values(X)
    np.testing.assert_allclose(e.base_value + sv.sum(axis=1), bundle.model.predict(X, raw_score=True), atol=1e-6)
    for i in range(20):
        codes = e.top_reasons(X.iloc[[i]])
        contribs = [c["contribution"] for c in codes]
        assert len(codes) <= 3 and all(c > 0 for c in contribs) and contribs == sorted(contribs, reverse=True)
        assert all(c["code"] in bundle.features and c["description"] for c in codes)


def _txn(**kw):
    t = {"step": 400, "type": "PAYMENT", "amount": 500.0, "nameOrig": "C100000001", "oldbalanceOrg": 10_000.0,
         "nameDest": "M200000002", "oldbalanceDest": 0.0}
    return t | kw


def _audit_payloads(db):
    con = sqlite3.connect(db)
    try:
        return [json.loads(p) for (p,) in con.execute(
            "SELECT payload FROM audit_log WHERE event_type='payment_decision' ORDER BY seq")]
    finally:
        con.close()


def test_api_returns_reason_codes_for_flagged_decisions_and_audits_them(registry, tmp_path):
    from fastapi.testclient import TestClient

    from frp.api import create_app
    db = tmp_path / "audit.db"
    client = TestClient(create_app(tracking_uri=registry["uri"], audit_db=db))
    ok = client.post("/v1/score", json=_txn()).json()
    assert ok["decision"] == "allow" and ok["reason_codes"] == []
    flagged = client.post("/v1/score", json=_txn(type="TRANSFER", amount=181_000.0, oldbalanceOrg=181_000.0,
                                                 nameDest="C300000003")).json()
    assert flagged["decision"] in ("step_up", "block")
    assert 1 <= len(flagged["reason_codes"]) <= 3
    assert all({"code", "description", "value", "contribution"} <= set(c) for c in flagged["reason_codes"])

    allow_rec, flagged_rec = _audit_payloads(db)
    assert allow_rec["reason_codes"] == []
    assert flagged_rec["reason_codes"] == [{"code": c["code"], "contribution": c["contribution"]}
                                           for c in flagged["reason_codes"]]   # values/text stay out of the log
    assert client.get("/v1/audit/verify").json()["valid"]


def test_scorer_without_explanations_still_writes_audit(bundle, tmp_path):
    from frp.scoring import FraudScorer
    s = FraudScorer(bundle, audit_db=tmp_path / "a.db", explain=False)
    r = s.score(_txn(type="TRANSFER", amount=181_000.0, oldbalanceOrg=181_000.0, nameDest="C300000003"))
    assert r["reason_codes"] == [] and r["audit"]["seq"] == 1
    assert _audit_payloads(tmp_path / "a.db")[0]["reason_codes"] == []


def test_explain_run_writes_reports(bundle, synthetic_df, tmp_path):
    res = run(bundle=bundle, df=synthetic_df, out_dir=tmp_path, legit_sample=2_000, n_latency=30)
    for f in ("explainability.md", "explainability.json", "shap_global.csv", "shap_latency.json",
              "figures/shap_summary.png", "figures/shap_importance.png"):
        assert (tmp_path / f).exists(), f
    assert res["max_additivity_error"] < 1e-6
    lat = json.loads((tmp_path / "shap_latency.json").read_text())
    assert lat["model_version"] == bundle.model_sha and lat["shap_call_ms"]["p95"] > 0


def test_machine_description_is_complete():
    from frp.machine import describe, one_line
    m = describe()
    assert m["cpu"] and m["logical_cpus"] >= 1 and m["power_source"] in ("battery", "mains (plugged in)", "unknown")
    assert "logical CPUs" in one_line(m)
