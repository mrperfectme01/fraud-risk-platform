"""Feature engineering shared by offline training and the real-time API (one code path)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TX_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
OUTFLOW_TYPES = ["CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

FEATURES = ["amount", "log_amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
            "newbalanceDest", "err_balance_orig", "err_balance_dest", "amount_to_balance",
            "orig_drained", "orig_zero_balance", "dest_zero_both", "dest_is_merchant",
            "hour_of_day"] + [f"type_{t}" for t in TX_TYPES]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    amt = df["amount"].astype(float)
    old_o = df["oldbalanceOrg"].astype(float)
    new_o = df["newbalanceOrig"].astype(float)
    old_d = df["oldbalanceDest"].astype(float)
    new_d = df["newbalanceDest"].astype(float)
    X = pd.DataFrame(index=df.index)
    X["amount"] = amt
    X["log_amount"] = np.log1p(amt)
    X["oldbalanceOrg"] = old_o
    X["newbalanceOrig"] = new_o
    X["oldbalanceDest"] = old_d
    X["newbalanceDest"] = new_d
    X["err_balance_orig"] = new_o + amt - old_o
    X["err_balance_dest"] = old_d + amt - new_d
    X["amount_to_balance"] = amt / (old_o + 1.0)
    X["orig_drained"] = ((old_o > 0) & ((amt - old_o).abs() < 0.01)).astype(np.int8)
    X["orig_zero_balance"] = ((old_o == 0) & (new_o == 0)).astype(np.int8)
    X["dest_zero_both"] = ((old_d == 0) & (new_d == 0)).astype(np.int8)
    X["dest_is_merchant"] = df["nameDest"].astype(str).str.startswith("M").astype(np.int8)
    X["hour_of_day"] = (df["step"].astype(int) % 24).astype(np.int8)
    typ = df["type"].astype(str)
    for t in TX_TYPES:
        X[f"type_{t}"] = (typ == t).astype(np.int8)
    return X[FEATURES]


def add_behavioural_state(df: pd.DataFrame) -> pd.DataFrame:
    """Batch equivalent of the API's in-memory state: outflow count for the customer in the
    current hour (including this txn) and cumulative outflow amount for the customer that day.
    Expects df in time order."""
    out = df.copy()
    out["hour_txn_count"] = 0
    out["day_cum_amount"] = 0.0
    is_out = out["type"].astype(str).isin(OUTFLOW_TYPES)
    o = out.loc[is_out, ["nameOrig", "step", "amount"]]
    out.loc[o.index, "hour_txn_count"] = o.groupby(["nameOrig", "step"], sort=False).cumcount() + 1
    out.loc[o.index, "day_cum_amount"] = o.groupby(
        [o["nameOrig"], o["step"] // 24], sort=False)["amount"].cumsum()
    return out
