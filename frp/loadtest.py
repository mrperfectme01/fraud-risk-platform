"""Load test POST /v1/score with Locust at several concurrency levels; write reports/load_test.{md,json}.

  python -m frp.loadtest                               # starts the API itself, 1/5/10/25/50 users x 60 s each
  python -m frp.loadtest --users 1,10 --seconds 30
  python -m frp.loadtest --host http://127.0.0.1:8000  # against an API you started yourself

The API started here uses its own audit trail (data/loadtest/), so load-test decisions don't mix with
the real one; every decision is still written to that trail and the chain is verified at the end.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config, machine

LEVELS = (1, 5, 10, 25, 50)
LOCUSTFILE = config.ROOT / "loadtest" / "locustfile.py"
WORK = config.ROOT / "data" / "loadtest"     # payloads, Locust CSVs, API log, load-test audit trail (not committed)
BODY_FIELDS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
               "oldbalanceDest", "newbalanceDest"]


# ---------------------------------------------------------------- payloads

def payloads_from(test_period: pd.DataFrame, n: int, seed: int = config.RANDOM_STATE) -> list[dict]:
    """A random sample of test-period transactions with their natural fraud mix, as API request bodies."""
    rows = test_period.sample(min(n, len(test_period)), random_state=seed)
    out = []
    for r in rows.to_dict("records"):
        out.append({k: (int(r[k]) if k == "step" else float(r[k]) if k not in ("type", "nameOrig", "nameDest")
                        else str(r[k])) for k in BODY_FIELDS if k in r})
    return out


def build_payloads(n: int = 5_000) -> tuple[Path, dict]:
    """Raw (not pseudonymised) PaySim rows from the final 15% of time: the API pseudonymises IDs itself."""
    from .data_sources import find_paysim_raw, load_paysim_csv
    meta = json.loads(config.PAYSIM_META.read_text())
    raw = config.DATA_RAW / meta["raw_file"]
    df = load_paysim_csv(raw if raw.exists() else find_paysim_raw()).sort_values("step", kind="stable")
    test = df.iloc[int(len(df) * 0.85):]
    sample = test.sample(min(n, len(test)), random_state=config.RANDOM_STATE)
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "payloads.json"
    path.write_text(json.dumps(payloads_from(sample, n)), encoding="utf-8")
    return path, {"transactions": len(sample), "frauds": int(sample["isFraud"].sum()),
                  "fraud_share": float(sample["isFraud"].mean()),
                  "first_step": int(sample["step"].min()), "last_step": int(sample["step"].max())}


# ---------------------------------------------------------------- locust

def parse_stats(stats_csv: Path) -> dict:
    """The 'Aggregated' row of Locust's --csv stats file."""
    with open(stats_csv, newline="", encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")
    n, fails = int(row["Request Count"]), int(row["Failure Count"])
    num = lambda k: float(row[k]) if row.get(k) not in (None, "", "N/A") else None  # noqa: E731
    return {"requests": n, "failures": fails, "error_rate": fails / n if n else None,
            "rps": num("Requests/s"), "p50_ms": num("50%"), "p95_ms": num("95%"), "p99_ms": num("99%"),
            "avg_ms": num("Average Response Time"), "max_ms": num("Max Response Time")}


def run_level(host: str, users: int, seconds: int, payloads: Path, out_prefix: Path) -> dict:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "locust", "-f", str(LOCUSTFILE), "--headless", "-u", str(users), "-r", str(users),
           "--run-time", f"{seconds}s", "--host", host, "--csv", str(out_prefix), "--only-summary",
           "--stop-timeout", "15", "--loglevel", "WARNING"]
    env = os.environ | {"FRP_LOADTEST_PAYLOADS": str(payloads)}
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=seconds + 120)
    stats = Path(f"{out_prefix}_stats.csv")
    if not stats.exists():
        raise RuntimeError(f"locust produced no stats (exit {proc.returncode}): {proc.stderr[-2000:]}")
    return {"users": users, "seconds": seconds, "wall_seconds": round(time.time() - t0, 1), **parse_stats(stats)}


# ---------------------------------------------------------------- API process

def _get(url: str, timeout: float = 30) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:      # /v1/audit/verify answers 409 when the chain is broken
        return json.loads(e.read())


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_api(port: int, audit_db: Path, log_path: Path) -> subprocess.Popen:
    """One uvicorn process, one worker, access log off (the audit trail is the per-request record)."""
    env = os.environ | {"FRP_AUDIT_DB": str(audit_db), "MLFLOW_DISABLE_AGENT_HINT": "1"}
    cmd = [sys.executable, "-W", "ignore", "-m", "uvicorn", "frp.api:create_app", "--factory",
           "--host", "127.0.0.1", "--port", str(port), "--workers", "1", "--no-access-log", "--log-level", "warning"]
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=config.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + 240
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"API exited during startup; see {log_path}")
        try:
            _get(f"http://127.0.0.1:{port}/health", timeout=3)
            return proc
        except OSError:
            time.sleep(2)
    proc.terminate()
    raise RuntimeError(f"API did not become healthy in time; see {log_path}")


# ---------------------------------------------------------------- run + report

def run(levels=LEVELS, seconds: int = 60, host: str | None = None, n_payloads: int = 5_000,
        payloads: Path | None = None, out_dir: Path = config.REPORTS, cooldown: int = 5) -> dict:
    WORK.mkdir(parents=True, exist_ok=True)
    payload_info = None
    if payloads is None:
        payloads, payload_info = build_payloads(n_payloads)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    proc, audit_db = None, None
    if host is None:
        port = free_port()
        audit_db = WORK / f"audit_{stamp}.db"
        print(f"[loadtest] starting API on port {port} (audit trail {audit_db.name})")
        proc = start_api(port, audit_db, WORK / f"api_{stamp}.log")
        host = f"http://127.0.0.1:{port}"
    try:
        health = _get(host + "/health")
        before = _get(host + "/v1/audit/verify", timeout=300)
        results = []
        for users in levels:
            r = run_level(host, users, seconds, payloads, WORK / f"locust_{stamp}_u{users}")
            print(f"[loadtest] {users:>3} users: {r['rps']:.1f} req/s, p50 {r['p50_ms']:.0f} ms, p95 {r['p95_ms']:.0f} ms, "
                  f"p99 {r['p99_ms']:.0f} ms, errors {r['failures']}/{r['requests']}")
            results.append(r)
            time.sleep(cooldown)
        after = _get(host + "/v1/audit/verify", timeout=300)
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=30)
    recorded = sum(r["requests"] - r["failures"] for r in results)
    added = after["entries"] - before["entries"]
    report = {"generated_at_utc": stamp, "host": host, "started_api": audit_db is not None,
              "model_version": health.get("model_version"), "model_sha": health.get("model_sha"),
              "settings": {"levels_users": list(levels), "seconds_per_level": seconds, "spawn_rate": "all users at once",
                           "think_time_s": float(os.environ.get("FRP_LOADTEST_WAIT_S", 0)), "cooldown_s": cooldown,
                           "api": "uvicorn, 1 process, 1 worker, access log off; scoring runs in the threadpool; "
                                  "audit trail in SQLite (WAL)",
                           "locust": "same machine as the API, one process"},
              "payloads": payload_info, "levels": results,
              "audit": {"valid": after["valid"], "entries_added": added, "successful_requests_recorded_by_locust": recorded},
              "machine": machine.describe()}
    out_dir = Path(out_dir)
    (out_dir / "load_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_md(report, out_dir / "load_test.md")
    print(f"[loadtest] audit chain valid: {after['valid']}; {added:,} entries added for {recorded:,} successful requests")
    return report


def write_md(r: dict, path: Path) -> None:
    s, p, a = r["settings"], r["payloads"], r["audit"]
    best = max(r["levels"], key=lambda x: x["rps"] or 0)
    L = ["# Load test: POST /v1/score", "",
         "_Generated by `python -m frp.loadtest`; don't edit by hand._", "",
         f"Model `{r['model_version']}` (`{r['model_sha']}`), run {r['generated_at_utc']}.", "",
         "| Users (requests in flight) | Requests | Requests/s | p50 ms | p95 ms | p99 ms | Max ms | Error rate |",
         "|---|---|---|---|---|---|---|---|"]
    for x in r["levels"]:
        L.append(f"| {x['users']} | {x['requests']:,} | {x['rps']:.1f} | {x['p50_ms']:.0f} | {x['p95_ms']:.0f} | "
                 f"{x['p99_ms']:.0f} | {x['max_ms']:.0f} | {x['error_rate']:.2%} |")
    above = [x for x in r["levels"] if x["users"] > best["users"]]
    tail = (f" With more users, requests queue: throughput stays between {min(x['rps'] for x in above):.1f} and "
            f"{max(x['rps'] for x in above):.1f} requests/s while latency grows with the number of users waiting."
            if above else "")
    L += ["", f"Peak throughput: {best['rps']:.1f} requests/s at {best['users']} users.{tail}", "",
          f"Audit trail: {a['entries_added']:,} entries added for {a['successful_requests_recorded_by_locust']:,} successful "
          f"requests counted by Locust (requests still in flight when a level stops are written but not counted); chain "
          f"{'valid' if a['valid'] else 'INVALID'} after the run.", "",
          "## Settings", "",
          f"* Load levels: {', '.join(map(str, s['levels_users']))} users, {s['seconds_per_level']} s each, "
          f"{s['spawn_rate']}, {s['think_time_s']} s think time (each user sends its next request as soon as the last "
          f"one returns), {s['cooldown_s']} s pause between levels.",
          f"* API: {s['api']}.",
          f"* Load generator: Locust, {s['locust']}, so the two compete for CPU.",
          ]
    if p:
        L.append(f"* Payloads: {p['transactions']:,} random test-period PaySim transactions (steps {p['first_step']}–"
                 f"{p['last_step']}) with their natural fraud share ({p['fraud_share']:.2%}); IDs are sent raw and "
                 "pseudonymised by the API.")
    L += [f"* Machine: {machine.one_line(r['machine'])}.", "",
          "Locust records response times in buckets (exact below 100 ms, then rounded to 2 significant digits), so "
          "percentiles above 100 ms are approximate.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--users", default=",".join(map(str, LEVELS)), help="comma-separated user counts")
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--host", default=None, help="test a running API instead of starting one")
    ap.add_argument("--payloads", type=int, default=5_000)
    a = ap.parse_args()
    run(levels=[int(u) for u in a.users.split(",")], seconds=a.seconds, host=a.host, n_payloads=a.payloads)


if __name__ == "__main__":
    main()
