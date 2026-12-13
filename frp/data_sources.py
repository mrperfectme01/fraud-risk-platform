"""Loaders for PaySim and UCI Bank Marketing, plus a PaySim-schema synthetic generator.

The synthetic generator exists so the full pipeline, API and tests run without a Kaggle account.
Headline numbers for reporting must come from the real PaySim file (6,362,620 rows).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

PAYSIM_COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
                  "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]
PAYSIM_DTYPES = {"step": "int32", "type": "category", "amount": "float64", "nameOrig": "string",
                 "oldbalanceOrg": "float64", "newbalanceOrig": "float64", "nameDest": "string",
                 "oldbalanceDest": "float64", "newbalanceDest": "float64", "isFraud": "int8",
                 "isFlaggedFraud": "int8"}
TX_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


def find_paysim_raw() -> Path | None:
    if config.PAYSIM_RAW.exists():
        return config.PAYSIM_RAW
    hits = sorted(config.DATA_RAW.glob("PS_*.csv"))
    return hits[0] if hits else None


def load_paysim_csv(path: Path, nrows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=PAYSIM_DTYPES, nrows=nrows)
    missing = set(PAYSIM_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is not a PaySim file; missing columns {sorted(missing)}")
    return df[PAYSIM_COLUMNS]


def load_bank_csv(path: Path = config.BANK_RAW) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    if "y" not in df.columns:
        raise ValueError(f"{path} does not look like UCI bank-full.csv")
    return df


def _ids(rng: np.random.Generator, prefix: str, n: int) -> np.ndarray:
    return np.char.add(prefix, rng.integers(10**8, 2 * 10**9, size=n).astype(str))


def generate_synthetic_paysim(n_rows: int = 500_000, fraud_rate: float = 0.0013,
                              seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """PaySim-schema data with PaySim's documented fraud mechanics: fraudsters TRANSFER a
    victim's balance to a mule account, then CASH_OUT it. Noise is added (legit drains,
    partial-amount fraud, zero-balance legit transfers) so no single feature is a perfect tell."""
    rng = np.random.default_rng(seed)
    n_pairs = max(1, int(round(n_rows * fraud_rate / 2)))
    n_legit = n_rows - 2 * n_pairs

    # ---- legitimate traffic
    t = rng.choice(TX_TYPES, size=n_legit, p=[0.22, 0.352, 0.0065, 0.3375, 0.084])
    step = 1 + (rng.beta(1.2, 2.2, n_legit) * 742).astype(int)
    amount = np.empty(n_legit)
    for ty, (mu, sd) in {"CASH_IN": (11.6, 1.0), "CASH_OUT": (11.8, 0.9), "DEBIT": (8.4, 1.0),
                         "PAYMENT": (8.9, 1.0), "TRANSFER": (12.8, 1.1)}.items():
        m = t == ty
        amount[m] = rng.lognormal(mu, sd, m.sum())
    amount = np.minimum(amount, 9.9e7)
    old_o = np.where(rng.random(n_legit) < 0.33, 0.0, rng.lognormal(10.8, 1.8, n_legit))
    outflow = t != "CASH_IN"
    legit_drain = (outflow & (old_o > 0) & np.isin(t, ["CASH_OUT", "TRANSFER"])
                   & (rng.random(n_legit) < 0.03))
    amount = np.where(legit_drain, old_o, amount)
    new_o = np.where(outflow, np.maximum(old_o - amount, 0.0), old_o + amount)
    new_o = np.where(outflow & (old_o == 0), 0.0, new_o)

    merchant = t == "PAYMENT"
    name_dest = np.where(merchant, _ids(rng, "M", n_legit), _ids(rng, "C", n_legit))
    old_d = np.where(merchant | (rng.random(n_legit) < 0.35), 0.0, rng.lognormal(12.5, 1.8, n_legit))
    new_d = np.where(t == "CASH_IN", np.maximum(old_d - amount, 0.0), old_d + amount)
    new_d = np.where(merchant, 0.0, new_d)
    unrecorded = (t == "TRANSFER") & (rng.random(n_legit) < 0.08)
    old_d[unrecorded] = 0.0
    new_d[unrecorded] = 0.0
    legit = pd.DataFrame({"step": step, "type": t, "amount": amount,
                          "nameOrig": _ids(rng, "C", n_legit), "oldbalanceOrg": old_o,
                          "newbalanceOrig": new_o, "nameDest": name_dest,
                          "oldbalanceDest": old_d, "newbalanceDest": new_d,
                          "isFraud": 0, "isFlaggedFraud": 0})

    # ---- fraud: TRANSFER victim -> mule, then CASH_OUT mule -> agent, same step
    f_step = rng.integers(1, 744, n_pairs)
    victim_bal = rng.lognormal(12.3, 1.6, n_pairs)
    partial = rng.random(n_pairs) < 0.15
    f_amt = np.where(partial, victim_bal * rng.uniform(0.3, 0.9, n_pairs), victim_bal)
    f_amt = np.minimum(f_amt, 1e7)                       # PaySim caps a fraud transfer at 10M
    mule_pool = _ids(rng, "C", max(10, n_pairs // 4))   # mules receive repeatedly
    mules = rng.choice(mule_pool, n_pairs)
    zero_dest = rng.random(n_pairs) < 0.7
    tr_old_d = np.where(zero_dest, 0.0, rng.lognormal(11, 1.5, n_pairs))
    transfer = pd.DataFrame({"step": f_step, "type": "TRANSFER", "amount": f_amt,
                             "nameOrig": _ids(rng, "C", n_pairs), "oldbalanceOrg": victim_bal,
                             "newbalanceOrig": np.maximum(victim_bal - f_amt, 0.0),
                             "nameDest": mules, "oldbalanceDest": tr_old_d,
                             "newbalanceDest": np.where(zero_dest, 0.0, tr_old_d + f_amt),
                             "isFraud": 1, "isFlaggedFraud": (f_amt >= 1e7).astype(int)})
    co_old_d = rng.lognormal(12, 1.5, n_pairs)
    cashout = pd.DataFrame({"step": f_step, "type": "CASH_OUT", "amount": f_amt,
                            "nameOrig": mules, "oldbalanceOrg": f_amt, "newbalanceOrig": 0.0,
                            "nameDest": _ids(rng, "C", n_pairs), "oldbalanceDest": co_old_d,
                            "newbalanceDest": co_old_d + f_amt, "isFraud": 1, "isFlaggedFraud": 0})

    df = pd.concat([legit, transfer, cashout], ignore_index=True)
    money = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    df[money] = df[money].round(2)
    df = df.sample(frac=1, random_state=seed).sort_values("step", kind="stable").reset_index(drop=True)
    return df.astype({k: v for k, v in PAYSIM_DTYPES.items() if k in df.columns})[PAYSIM_COLUMNS]
