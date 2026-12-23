"""Feature engineering shared by offline training and the real-time API (one code path)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TX_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
OUTFLOW_TYPES = ["CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

# Production features: only what is known at authorisation time, BEFORE the payment posts.
FEATURES = ["amount", "log_amount", "oldbalanceOrg", "oldbalanceDest", "amount_to_balance",
            "orig_drained", "orig_zero_balance_pre", "dest_zero_balance_pre", "dest_is_merchant",
            "hour_of_day"] + [f"type_{t}" for t in TX_TYPES]

# Benchmark only: adds post-transaction balances. In PaySim these encode how the simulator
# books fraud vs legit (target leakage) and they do not exist when a real-time decision is made.
POST_TXN_FEATURES = ["newbalanceOrig", "newbalanceDest", "err_balance_orig", "err_balance_dest",
                     "orig_zero_balance", "dest_zero_both"]
ALL_FEATURES = FEATURES + POST_TXN_FEATURES

# Ablations. PaySim fraud almost always moves the account's exact full balance, so these sets
# remove that giveaway to show what the model learns without it.
DRAIN_FEATURES = ["orig_drained", "amount_to_balance"]          # encode amount == balance directly
ORIGIN_BALANCE_FEATURES = ["oldbalanceOrg", "orig_zero_balance_pre"]  # needed to reconstruct it
FEATURES_NO_DRAIN = [f for f in FEATURES if f not in DRAIN_FEATURES]
FEATURES_NO_ORIGIN_BALANCE = [f for f in FEATURES_NO_DRAIN if f not in ORIGIN_BALANCE_FEATURES]


def drained_mask(df: pd.DataFrame) -> np.ndarray:
    """True where the payment moves the origin account's exact available balance."""
    old = df["oldbalanceOrg"].to_numpy(float)
    return (old > 0) & (np.abs(df["amount"].to_numpy(float) - old) < 0.01)


def hard_fraud_mask(df: pd.DataFrame) -> np.ndarray:
    """Fraud that does NOT follow the full-balance-drain pattern."""
    return (df["isFraud"].to_numpy() == 1) & ~drained_mask(df)


def build_features(df: pd.DataFrame, features: list[str] = FEATURES) -> pd.DataFrame:
    zeros = pd.Series(0.0, index=df.index)
    amt = df["amount"].astype(float)
    old_o = df["oldbalanceOrg"].astype(float)
    new_o = df["newbalanceOrig"].astype(float) if "newbalanceOrig" in df else zeros
    old_d = df["oldbalanceDest"].astype(float)
    new_d = df["newbalanceDest"].astype(float) if "newbalanceDest" in df else zeros
    X = pd.DataFrame(index=df.index)
    X["orig_zero_balance_pre"] = (old_o == 0).astype(np.int8)
    X["dest_zero_balance_pre"] = (old_d == 0).astype(np.int8)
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
    return X[features]


def build_feature_row(txn: dict, features: list[str] = FEATURES) -> pd.DataFrame:
    """One transaction -> the same features as build_features, without per-column pandas work (the API
    scores one payment at a time, where that overhead dominated). tests/test_feature_row.py checks the
    two give identical values on thousands of rows."""
    amt = float(txn["amount"])
    old_o, old_d = float(txn["oldbalanceOrg"]), float(txn["oldbalanceDest"])
    new_o, new_d = float(txn.get("newbalanceOrig", 0.0)), float(txn.get("newbalanceDest", 0.0))
    typ = str(txn["type"])
    v = {"orig_zero_balance_pre": float(old_o == 0), "dest_zero_balance_pre": float(old_d == 0),
         "amount": amt, "log_amount": float(np.log1p(amt)), "oldbalanceOrg": old_o, "newbalanceOrig": new_o,
         "oldbalanceDest": old_d, "newbalanceDest": new_d,
         "err_balance_orig": new_o + amt - old_o, "err_balance_dest": old_d + amt - new_d,
         "amount_to_balance": amt / (old_o + 1.0),
         "orig_drained": float(old_o > 0 and abs(amt - old_o) < 0.01),
         "orig_zero_balance": float(old_o == 0 and new_o == 0), "dest_zero_both": float(old_d == 0 and new_d == 0),
         "dest_is_merchant": float(str(txn["nameDest"]).startswith("M")), "hour_of_day": float(int(txn["step"]) % 24),
         **{f"type_{t}": float(typ == t) for t in TX_TYPES}}
    return pd.DataFrame(np.array([[v[f] for f in features]], dtype=float), columns=features)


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
