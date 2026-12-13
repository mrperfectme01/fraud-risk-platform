"""Load pseudonymised PaySim into SQLite and run the fraud-profiling SQL; plus a Python profile."""
from __future__ import annotations

import re
import sqlite3
import time

import numpy as np
import pandas as pd

from . import config


def load_to_sqlite(df: pd.DataFrame | None = None) -> None:
    df = pd.read_parquet(config.PAYSIM_MASKED) if df is None else df
    config.PAYMENTS_DB.unlink(missing_ok=True)
    t0 = time.time()
    with sqlite3.connect(config.PAYMENTS_DB) as con:
        con.execute("PRAGMA journal_mode=OFF")
        con.execute("PRAGMA synchronous=OFF")
        df.astype({"type": str, "nameOrig": str, "nameDest": str}).to_sql(
            "transactions", con, index=False, chunksize=200_000)
        con.execute("CREATE INDEX idx_fraud ON transactions(isFraud, type, step)")
        con.execute("CREATE INDEX idx_type ON transactions(type)")
    print(f"[sql] loaded {len(df):,} rows into {config.PAYMENTS_DB.name} in {time.time() - t0:.0f}s")


def parse_queries(sql_text: str) -> list[tuple[str, str]]:
    parts = re.split(r"^-- name:\s*(\w+)\s*$", sql_text, flags=re.M)
    return [(parts[i], parts[i + 1].strip()) for i in range(1, len(parts), 2)]


def run_profile_queries() -> dict[str, pd.DataFrame]:
    out_dir = config.REPORTS / "sql"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    queries = parse_queries((config.SQL_DIR / "fraud_profiling.sql").read_text())
    with sqlite3.connect(config.PAYMENTS_DB) as con:
        for name, sql in queries:
            res = pd.read_sql_query(sql, con)
            res.to_csv(out_dir / f"{name}.csv", index=False)
            res.to_csv(config.POWERBI_DATA / f"profile_{name}.csv", index=False)
            results[name] = res
            print(f"[sql] {name}: {len(res)} rows")
    return results


def python_profile(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Same questions answered in pandas: balance-error distribution, fraud vs legit."""
    df = pd.read_parquet(config.PAYSIM_MASKED) if df is None else df
    d = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]
    err_orig = d["newbalanceOrig"] + d["amount"] - d["oldbalanceOrg"]
    err_dest = d["oldbalanceDest"] + d["amount"] - d["newbalanceDest"]
    prof = pd.DataFrame({
        "isFraud": d["isFraud"].to_numpy(),
        "amount": d["amount"].to_numpy(),
        "err_balance_orig_nonzero": (np.abs(err_orig) > 0.01).to_numpy(),
        "err_balance_dest_nonzero": (np.abs(err_dest) > 0.01).to_numpy(),
        "amount_to_balance": (d["amount"] / (d["oldbalanceOrg"] + 1)).to_numpy(),
    })
    summary = prof.groupby("isFraud").agg(
        txns=("amount", "size"), median_amount=("amount", "median"),
        p95_amount=("amount", lambda s: s.quantile(0.95)),
        share_err_orig=("err_balance_orig_nonzero", "mean"),
        share_err_dest=("err_balance_dest_nonzero", "mean"),
        median_amount_to_balance=("amount_to_balance", "median")).reset_index()
    summary.to_csv(config.REPORTS / "python_profile_transfer_cashout.csv", index=False)
    print("[profile] fraud vs legit (TRANSFER/CASH_OUT):\n" + summary.round(3).to_string(index=False))
    return summary


def run() -> None:
    df = pd.read_parquet(config.PAYSIM_MASKED)
    load_to_sqlite(df)
    run_profile_queries()
    python_profile(df)
