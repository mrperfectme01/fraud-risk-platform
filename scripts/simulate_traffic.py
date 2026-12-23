"""Replay test-period transactions through the scoring API, then verify the audit chain.

  python scripts/simulate_traffic.py                       # in-process (no server needed)
  python scripts/simulate_traffic.py --url http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frp import config  # noqa: E402
from frp.data_sources import PAYSIM_COLUMNS, find_paysim_raw, load_paysim_csv  # noqa: E402


def sample_transactions(n: int, fraud_share: float) -> pd.DataFrame:
    """Raw (un-masked) rows from the final 15% of time, i.e. the model's unseen test period.
    The API pseudonymises the IDs itself, exactly as it would for live traffic."""
    meta = json.loads(config.PAYSIM_META.read_text())
    raw = config.DATA_RAW / meta["raw_file"]
    if not raw.exists():
        raw = find_paysim_raw()
    df = load_paysim_csv(raw).sort_values("step", kind="stable")
    test = df.iloc[int(len(df) * 0.85):]
    n_f = min(int(n * fraud_share), int(test.isFraud.sum()))
    s = pd.concat([test[test.isFraud == 1].sample(n_f, random_state=1),
                   test[test.isFraud == 0].sample(n - n_f, random_state=1)])
    return s.sort_values("step", kind="stable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--fraud-share", type=float, default=0.1)
    ap.add_argument("--url")
    a = ap.parse_args()
    txns = sample_transactions(a.n, a.fraud_share)

    if a.url:
        def post(body):
            req = urllib.request.Request(a.url + "/v1/score", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read())

        def verify():
            try:
                with urllib.request.urlopen(a.url + "/v1/audit/verify") as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                return json.loads(e.read())
    else:
        from fastapi.testclient import TestClient

        from frp.api import create_app
        client = TestClient(create_app())
        post = lambda body: client.post("/v1/score", json=body).json()  # noqa: E731
        verify = lambda: client.get("/v1/audit/verify").json()          # noqa: E731

    results = []
    for i, row in enumerate(txns.to_dict("records")):
        body = {k: row[k] for k in PAYSIM_COLUMNS if k not in ("isFraud", "isFlaggedFraud")}
        body = {k: (int(v) if k == "step" else float(v) if isinstance(v, float) else str(v)) for k, v in body.items()}
        body["transaction_id"] = f"SIM-{i:06d}"
        r = post(body)
        results.append({"isFraud": int(row["isFraud"]), "decision": r["decision"], "latency_ms": r["latency_ms"]})

    res = pd.DataFrame(results)
    print(pd.crosstab(res["isFraud"].map({0: "legit", 1: "fraud"}), res["decision"], margins=True))
    print(f"\nlatency ms: p50 {res.latency_ms.median():.1f}  p95 {res.latency_ms.quantile(0.95):.1f}")
    audit = verify()
    print("audit chain:", audit)
    health = (json.loads(urllib.request.urlopen(a.url + "/health").read()) if a.url
              else client.get("/health").json())
    fraud, legit = res["isFraud"] == 1, res["isFraud"] == 0
    out = {"model_version": health["model_version"], "model_sha": health.get("model_sha"), "mode": "http" if a.url else "in-process", "n": len(res),
           "fraud": int(fraud.sum()), "legit": int(legit.sum()),
           "fraud_blocked": int((fraud & (res.decision == "block")).sum()),
           "fraud_stepped_up": int((fraud & (res.decision == "step_up")).sum()),
           "fraud_allowed": int((fraud & (res.decision == "allow")).sum()),
           "legit_blocked": int((legit & (res.decision == "block")).sum()),
           "legit_stepped_up": int((legit & (res.decision == "step_up")).sum()),
           "latency_ms_p50": float(res.latency_ms.median()), "latency_ms_p95": float(res.latency_ms.quantile(0.95)),
           "audit_valid": bool(audit["valid"]), "audit_entries": int(audit["entries"])}
    (config.REPORTS / "api_replay.json").write_text(json.dumps(out, indent=2))
    print(f"saved {config.REPORTS / 'api_replay.json'}")


if __name__ == "__main__":
    main()
