"""PII handling aligned to the Digital Personal Data Protection Act, 2023 (DPDP Act).

Principles applied in code:
  * Data minimisation  - only columns needed for the stated purpose are kept.
  * Pseudonymisation   - customer/account identifiers are replaced by keyed HMAC-SHA256 tokens
                         before any analysis, modelling, logging or export. Raw IDs never leave
                         the ingestion step.
  * Purpose limitation - every processing run writes a record of purpose, fields masked,
                         fields dropped and fields retained (reports/privacy/).
  * Display masking    - anything shown to a human uses partial masking (C12*****815).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config


def _salt(salt: str | None) -> bytes:
    s = config.PII_SALT if salt is None else salt
    if s == config.DEV_SALT:
        warnings.warn("Using the development PII salt; set FRP_PII_SALT in any shared environment.",
                      stacklevel=3)
    return s.encode()


MIN_SALT_LENGTH = 32


def require_salt() -> None:
    """Fail closed: services must not run with a missing, development or short pseudonymisation key."""
    s = config.PII_SALT
    if not s or s == config.DEV_SALT or len(s) < MIN_SALT_LENGTH:
        raise RuntimeError(
            f"FRP_PII_SALT is missing, is the development key, or is shorter than {MIN_SALT_LENGTH} characters. "
            "Set it as an environment variable; it must never be stored in code, config files or MLflow.")


def pseudonymise(value: str, salt: str | None = None) -> str:
    """Deterministic keyed token. Keeps PaySim's C (customer) / M (merchant) prefix, which is a
    non-identifying attribute the model and rules use."""
    value = str(value)
    prefix = value[0] if value[:1] in ("C", "M") else "X"
    digest = hmac.new(_salt(salt), value.encode(), hashlib.sha256).hexdigest()[:16]
    return f"{prefix}{digest}"


def pseudonymise_series(s: pd.Series, salt: str | None = None) -> pd.Series:
    key = _salt(salt)
    s = s.astype(str)
    mapping = {}
    for u in pd.unique(s):
        prefix = u[0] if u[:1] in ("C", "M") else "X"
        mapping[u] = prefix + hmac.new(key, u.encode(), hashlib.sha256).hexdigest()[:16]
    return s.map(mapping)


def mask_for_display(value: str) -> str:
    v = str(value)
    if len(v) <= 6:
        return "*" * len(v)
    return v[:3] + "*" * (len(v) - 6) + v[-3:]


def write_processing_record(dataset: str, purpose: str, pseudonymised: list[str],
                            dropped: list[str], retained: list[str], rows: int,
                            out_dir: Path | None = None) -> Path:
    out_dir = out_dir or (config.REPORTS / "privacy")
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "dataset": dataset,
        "processed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": purpose,
        "legal_reference": "Digital Personal Data Protection Act, 2023 - purpose limitation, "
                           "data minimisation, reasonable security safeguards",
        "rows": rows,
        "pseudonymised_fields": pseudonymised,
        "pseudonymisation_method": "HMAC-SHA256 keyed token (key held outside the dataset)",
        "dropped_fields": dropped,
        "retained_fields": retained,
        "dev_salt_in_use": config.PII_SALT == config.DEV_SALT,
    }
    path = out_dir / f"processing_record_{dataset}.json"
    path.write_text(json.dumps(record, indent=2))
    return path
