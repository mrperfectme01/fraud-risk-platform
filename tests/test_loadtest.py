import json
import threading
import time

import pytest

from frp import loadtest
from frp.scoring import validate

STATS_HEADER = ("Type,Name,Request Count,Failure Count,Median Response Time,Average Response Time,Min Response Time,"
                "Max Response Time,Average Content Size,Requests/s,Failures/s,50%,66%,75%,80%,90%,95%,98%,99%,99.9%,"
                "99.99%,100%")


def test_parse_stats_reads_the_aggregated_row(tmp_path):
    f = tmp_path / "x_stats.csv"
    f.write_text(STATS_HEADER + "\n"
                 "POST,POST /v1/score,1000,10,80,90.5,40,900,700,16.6,0.1,80,90,100,110,150,200,300,400,800,900,900\n"
                 ",Aggregated,1000,10,80,90.5,40,900,700,16.6,0.1,80,90,100,110,150,200,300,400,800,900,900\n")
    s = loadtest.parse_stats(f)
    assert s["requests"] == 1000 and s["failures"] == 10 and s["error_rate"] == pytest.approx(0.01)
    assert (s["rps"], s["p50_ms"], s["p95_ms"], s["p99_ms"], s["max_ms"]) == (16.6, 80, 200, 400, 900)


def test_payloads_are_valid_api_requests(synthetic_df):
    for body in loadtest.payloads_from(synthetic_df, 200):
        assert validate(body) == []


def test_short_locust_run_against_a_live_api(registry, synthetic_df, tmp_path):
    """Real Locust process against a real HTTP server serving the test registry's production model."""
    import uvicorn

    from frp.api import create_app
    from frp.audit import AuditTrail
    audit_db = tmp_path / "audit.db"
    port = loadtest.free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(tracking_uri=registry["uri"], audit_db=audit_db),
                                           host="127.0.0.1", port=port, log_level="warning", access_log=False))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    payloads = tmp_path / "payloads.json"
    payloads.write_text(json.dumps(loadtest.payloads_from(synthetic_df, 300)))
    try:
        r = loadtest.run_level(f"http://127.0.0.1:{port}", users=2, seconds=4, payloads=payloads,
                               out_prefix=tmp_path / "locust")
    finally:
        server.should_exit = True
        t.join(timeout=15)
    assert r["requests"] > 0 and r["failures"] == 0 and r["p95_ms"] > 0
    v = AuditTrail(audit_db).verify()
    assert v["valid"] and v["entries"] >= r["requests"]       # every scored request was audited
