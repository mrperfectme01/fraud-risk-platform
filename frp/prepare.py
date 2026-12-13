"""Ingestion: pseudonymise identifiers and minimise fields before any analysis (DPDP Act, 2023)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config
from .data_sources import load_bank_csv, load_paysim_csv
from .privacy import pseudonymise_series, write_processing_record


def prepare_paysim(raw_path: Path, source_label: str) -> pd.DataFrame:
    df = load_paysim_csv(raw_path)
    df["nameOrig"] = pseudonymise_series(df["nameOrig"])
    df["nameDest"] = pseudonymise_series(df["nameDest"])
    df.to_parquet(config.PAYSIM_MASKED, index=False)
    meta = {"source": source_label, "raw_file": raw_path.name, "rows": len(df),
            "fraud_rows": int(df["isFraud"].sum())}
    config.PAYSIM_META.write_text(json.dumps(meta, indent=2))
    write_processing_record(
        "paysim", "Fraud-risk analytics and fraud-scoring model development",
        pseudonymised=["nameOrig", "nameDest"], dropped=[], retained=list(df.columns), rows=len(df))
    print(f"[prepare] PaySim ({source_label}): {len(df):,} rows, {meta['fraud_rows']:,} fraud "
          f"-> {config.PAYSIM_MASKED.name}")
    return df


def prepare_bank() -> pd.DataFrame:
    df = load_bank_csv()
    df.insert(0, "customer_ref", pseudonymise_series(pd.Series([f"CUST{i:06d}" for i in range(len(df))])))
    # 'duration' is the length of the campaign call: only known after the outcome -> target leakage,
    # and not needed for the purpose, so it is dropped (minimisation).
    dropped = ["duration"]
    df = df.drop(columns=dropped)
    df.to_parquet(config.BANK_MASKED, index=False)
    write_processing_record(
        "bank_marketing", "Cross-sell propensity scoring for relationship-manager lead ranking",
        pseudonymised=["customer_ref (surrogate key)"], dropped=dropped, retained=list(df.columns),
        rows=len(df))
    print(f"[prepare] Bank Marketing: {len(df):,} rows -> {config.BANK_MASKED.name}")
    return df
