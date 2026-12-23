"""Control catalogue and decision engine.

Each control is mapped to the control area of the RBI Master Direction on Digital Payment
Security Controls (issued 18 Feb 2021) that it implements. The mapping names the
Direction's subject areas; confirm paragraph numbers against the published text before quoting
them in a formal audit document.

Decision = most severe action of all controls that fire: allow < step_up < block.
The same vectorised function serves batch evaluation and the single-transaction API path.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import config

ACTIONS = ["allow", "step_up", "block"]
SEVERITY = {a: i for i, a in enumerate(ACTIONS)}
RBI_MD = "RBI Master Direction on Digital Payment Security Controls (2021)"


@dataclass(frozen=True)
class Control:
    id: str
    name: str
    logic: str
    action: str
    rbi_area: str


CONTROLS: list[Control] = [
    Control("C01", "High-value outflow",
            f"TRANSFER/CASH_OUT amount >= {config.HIGH_VALUE_LIMIT:,}",
            "step_up", "Authentication framework: risk-based additional factor of authentication "
                       "for high-value transactions"),
    Control("C02", "Full-balance drain",
            f"TRANSFER/CASH_OUT taking >= {config.DRAIN_RATIO:.0%} of the available (pre-payment) balance",
            "step_up", "Fraud risk management: monitoring of transactions for unusual behaviour"),
    Control("C03", "Velocity (soft)",
            f"> {config.VELOCITY_SOFT} outflows by one customer within the same hour",
            "step_up", "Fraud risk management: velocity checks"),
    Control("C04", "Velocity (hard)",
            f"> {config.VELOCITY_HARD} outflows by one customer within the same hour",
            "block", "Fraud risk management: velocity checks"),
    Control("C05", "Daily cumulative limit",
            f"Customer's cumulative outflow for the day > {config.DAILY_CUMULATIVE_LIMIT:,}",
            "step_up", "Fraud risk management: transaction limits"),
    Control("C06", "Mule-account watchlist",
            "Destination previously received confirmed fraud (pseudonymised watchlist)",
            "step_up", "Fraud risk management: negative lists / beneficiary risk"),
    Control("M01", "ML risk score: step-up band",
            f"Model score above the threshold that challenges {config.FPR_BUDGET_STEP_UP:.1%} of legit traffic",
            "step_up", "Fraud risk management: risk-based transaction monitoring"),
    Control("M02", "ML risk score: block band",
            f"Model score above the threshold that blocks {config.FPR_BUDGET_BLOCK:.2%} of legit traffic",
            "block", "Fraud risk management: real-time declining of high-risk transactions"),
]

GOVERNANCE_CONTROLS: list[Control] = [
    Control("A01", "Tamper-evident decision log",
            "Every decision appended to a SHA-256 hash-chained, append-only audit trail",
            "log", "Generic security controls: audit trails, logging and monitoring"),
    Control("A02", "Pseudonymised identifiers",
            "Customer/account IDs replaced by HMAC tokens before scoring, logging or export",
            "log", "Generic security controls: data security (with DPDP Act, 2023)"),
]


def catalogue() -> list[dict]:
    return [asdict(c) | {"framework": RBI_MD} for c in CONTROLS + GOVERNANCE_CONTROLS]


def control_hits(df: pd.DataFrame, scores: np.ndarray, t_step_up: float, t_block: float,
                 watchlist: set[str]) -> dict[str, np.ndarray]:
    typ = df["type"].astype(str).to_numpy()
    amt = df["amount"].to_numpy(float)
    old = df["oldbalanceOrg"].to_numpy(float)
    big_types = np.isin(typ, ["TRANSFER", "CASH_OUT"])
    hour_cnt = df["hour_txn_count"].to_numpy() if "hour_txn_count" in df else np.zeros(len(df))
    day_cum = df["day_cum_amount"].to_numpy(float) if "day_cum_amount" in df else np.zeros(len(df))
    return {
        "C01": big_types & (amt >= config.HIGH_VALUE_LIMIT),
        "C02": big_types & (old > 0) & (amt >= config.DRAIN_RATIO * old) & (amt <= old + 0.01),
        "C03": hour_cnt > config.VELOCITY_SOFT,
        "C04": hour_cnt > config.VELOCITY_HARD,
        "C05": day_cum > config.DAILY_CUMULATIVE_LIMIT,
        "C06": df["nameDest"].astype(str).isin(watchlist).to_numpy(),
        "M01": scores > t_step_up,
        "M02": scores > t_block,
    }


def decide(df: pd.DataFrame, scores: np.ndarray, t_step_up: float, t_block: float,
           watchlist: set[str], disabled: frozenset[str] = frozenset()
           ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """`disabled` switches controls off (used for ablations); their hits are reported as all-False."""
    hits = control_hits(df, scores, t_step_up, t_block, watchlist)
    for cid in disabled:
        hits[cid] = np.zeros(len(df), dtype=bool)
    sev = np.zeros(len(df), dtype=int)
    reasons = np.full(len(df), "", dtype=object)
    for c in CONTROLS:
        m = hits[c.id]
        sev = np.where(m, np.maximum(sev, SEVERITY[c.action]), sev)
        reasons = np.where(m, reasons + c.id + ";", reasons)
    decisions = np.array(ACTIONS)[sev]
    reasons = np.array([r.rstrip(";") for r in reasons], dtype=object)
    return decisions, reasons, hits


def effectiveness(hits: dict[str, np.ndarray], y: np.ndarray, amount: np.ndarray) -> pd.DataFrame:
    rows = []
    n_fraud, n_legit = int(y.sum()), int((y == 0).sum())
    for c in CONTROLS:
        m = hits[c.id]
        fh, lh = int((m & (y == 1)).sum()), int((m & (y == 0)).sum())
        rows.append({"control_id": c.id, "control": c.name, "action": c.action,
                     "rbi_area": c.rbi_area, "hits": int(m.sum()), "fraud_hits": fh, "legit_hits": lh,
                     "precision": round(fh / max(fh + lh, 1), 4),
                     "fraud_recall": round(fh / max(n_fraud, 1), 4),
                     "legit_hit_rate": round(lh / max(n_legit, 1), 6),
                     "fraud_amount_hit": round(float(amount[m & (y == 1)].sum()), 2)})
    return pd.DataFrame(rows)
