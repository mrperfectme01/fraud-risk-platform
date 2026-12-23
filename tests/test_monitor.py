import json
import sqlite3

import pytest

from frp import monitor
from frp import registry as reg
from frp.audit import AuditTrail


def _fresh_registry(tmp_path, result):
    """A throwaway registry with the test model as production (other tests share the session one)."""
    from mlflow.tracking import MlflowClient
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    MlflowClient(uri).create_experiment("mon-exp", artifact_location=(tmp_path / "artifacts").as_uri())
    v = reg.log_training_run(result, "synthetic test data", tracking_uri=uri, reports_dir=None, experiment="mon-exp")
    audit = AuditTrail(tmp_path / "audit.db")
    reg.promote(v, "test setup", tracking_uri=uri, audit=audit)
    return uri, v, audit


def _events(db, event_type):
    con = sqlite3.connect(db)
    try:
        return [json.loads(p) for (p,) in con.execute(
            "SELECT payload FROM audit_log WHERE event_type=? ORDER BY seq", (event_type,))]
    finally:
        con.close()


def test_drift_report_separates_shifted_from_unshifted(registry, synthetic_df, tmp_path):
    bundle = reg.load_bundle(tracking_uri=registry["uri"])
    ref = synthetic_df.sample(5_000, random_state=1)
    same = synthetic_df.drop(ref.index).sample(5_000, random_state=2)
    shifted = same.copy()
    shifted["amount"] *= 20
    shifted["oldbalanceOrg"] *= 20
    shifted["oldbalanceDest"] *= 20
    shifted["type"] = "TRANSFER"
    quiet = monitor.drift_report(ref, same, bundle.model, tmp_path / "same.html")
    loud = monitor.drift_report(ref, shifted, bundle.model, tmp_path / "shifted.html")
    assert quiet["drift_share"] < 0.3 and not quiet["prediction_drift"]
    assert loud["drift_share"] >= 0.3 and "amount" in loud["drifted_features"]
    assert (tmp_path / "same.html").stat().st_size > 10_000 and (tmp_path / "shifted.html").exists()


def _m(recall, precision, p95):
    return {"recall": recall, "precision": precision, "latency_ms": {"p50": p95 / 2, "p95": p95}}


@pytest.mark.parametrize("chall, expected", [
    (_m(0.95, 0.80, 2.0), True),      # better recall, same precision, same speed
    (_m(0.90, 0.80, 2.0), False),     # a tie on recall is not a win
    (_m(0.95, 0.70, 2.0), False),     # lower precision
    (_m(0.95, 0.85, 2.5), False),     # 25% slower at p95
    (_m(0.95, 0.85, 2.39), True),     # 19.5% slower is allowed
])
def test_promotion_rule(chall, expected):
    ok, checks = monitor.decide_promotion(_m(0.90, 0.80, 2.0), chall)
    assert ok is expected and len(checks) == 3


def test_cycle_logs_every_decision_and_promotes_only_on_pass(trained_model_dir, synthetic_df, tmp_path, monkeypatch):
    _, result = trained_model_dir
    uri, v1, audit = _fresh_registry(tmp_path, result)
    out = tmp_path / "drift"
    # threshold 0 forces a retrain on every batch; the first decision is forced to pass to exercise promotion
    calls = []
    real = monitor.decide_promotion

    def first_passes(champ, chall, **kw):
        ok, why = real(champ, chall, **kw)
        calls.append(ok)
        return (True, why) if len(calls) == 1 else (ok, why)
    monkeypatch.setattr(monitor, "decide_promotion", first_passes)
    s = monitor.run_cycle(df=synthetic_df, tracking_uri=uri, out_dir=out, batch_steps=150, share_threshold=0.0,
                          audit=audit, max_batches=2, experiment="mon-exp")

    assert len(s["batches"]) == 2 and len(s["decisions"]) == 2
    for b in s["batches"]:
        assert (out / b["html"]).exists()
    assert (out / "drift_summary.md").exists() and (out / "cycle_summary.json").exists()
    assert len((out / "promotion_log.jsonl").read_text().strip().splitlines()) == 2

    decisions = _events(tmp_path / "audit.db", "promotion_decision")
    assert [d["challenger"] for d in decisions] == [d["challenger"] for d in s["decisions"]]
    assert s["decisions"][0]["decision"] == "promoted"
    promoted = s["decisions"][0]["challenger"].split("/")[-1]
    promotions = _events(tmp_path / "audit.db", "model_promotion")
    assert promotions[-1]["promoted_version"] == promoted or s["decisions"][1]["decision"] == "promoted"
    assert s["batches"][1]["champion"].endswith(f"/{promoted}")      # batch 2 is judged against the new champion

    from mlflow.tracking import MlflowClient
    mv = MlflowClient(uri).get_model_version("fraud-risk-lgbm", promoted)
    assert mv.tags["promotion_decision"] == "promoted"
    bundle = reg.load_bundle(tracking_uri=uri, version=promoted)
    assert bundle.train_window["last_step"] < s["batches"][0]["first_step"]   # no look-ahead
    assert audit.verify()["valid"]


def test_short_leftover_window_joins_the_previous_batch():
    import pandas as pd
    df = pd.DataFrame({"step": range(1, 744)})
    w = monitor.batch_windows(df, 378, 72)
    assert w[-1] == (666, 743) and all(b - a + 1 >= 36 for a, b in w)
    assert monitor.batch_windows(df, 378, 72)[:5] == [(378, 449), (450, 521), (522, 593), (594, 665), (666, 743)]
