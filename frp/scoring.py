"""Real-time scoring: validate -> pseudonymise -> features -> model -> rules -> decision -> reason codes -> audit."""
from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .audit import AuditTrail
from .controls import CONTROLS, decide
from .explain import ReasonExplainer
from .features import OUTFLOW_TYPES, TX_TYPES, build_feature_row
from .privacy import pseudonymise

REQUIRED_NUMERIC = ["amount", "oldbalanceOrg", "oldbalanceDest"]
OPTIONAL_NUMERIC = ["newbalanceOrig", "newbalanceDest"]   # post-payment; accepted, not used for decisions
CONTROL_NAMES = {c.id: c.name for c in CONTROLS}


def validate(txn: dict) -> list[str]:
    errors = []
    if not isinstance(txn, dict):
        return ["body must be a JSON object"]
    if txn.get("type") not in TX_TYPES:
        errors.append(f"type must be one of {TX_TYPES}")
    for f in ("nameOrig", "nameDest"):
        if not isinstance(txn.get(f), str) or not txn.get(f):
            errors.append(f"{f} must be a non-empty string")
    step = txn.get("step")
    if not isinstance(step, int) or isinstance(step, bool) or step < 1:
        errors.append("step must be a positive integer (simulation hour)")
    for f in REQUIRED_NUMERIC + [o for o in OPTIONAL_NUMERIC if o in txn]:
        v = txn.get(f)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not np.isfinite(v) or v < 0:
            errors.append(f"{f} must be a non-negative number")
    return errors


class BehaviourState:
    """Per-customer hourly outflow counts and daily cumulative outflow (in-memory; use Redis in prod)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._s: dict[str, dict] = {}

    def peek(self, cust: str, step: int, amount: float) -> tuple[int, float]:
        with self._lock:
            s = self._s.get(cust, {"hour": {}, "day": {}})
            return s["hour"].get(step, 0) + 1, s["day"].get(step // 24, 0.0) + amount

    def commit(self, cust: str, step: int, amount: float, blocked: bool) -> None:
        with self._lock:
            s = self._s.setdefault(cust, {"hour": {}, "day": {}})
            s["hour"][step] = s["hour"].get(step, 0) + 1          # attempts count toward velocity
            if not blocked:                                        # only executed value counts toward limit
                s["day"][step // 24] = s["day"].get(step // 24, 0.0) + amount
            s["hour"] = {k: v for k, v in s["hour"].items() if k > step - 24}
            s["day"] = {k: v for k, v in s["day"].items() if k >= step // 24 - 1}


class FraudScorer:
    """Scores one transaction with a model bundle loaded from the MLflow registry (see registry.load_bundle)."""

    def __init__(self, bundle, audit_db: Path | None = None, explain: bool = True):
        self.bundle = bundle
        self.explainer = ReasonExplainer(bundle.model, bundle.features) if explain else None
        self.model = bundle.model
        self.watchlist = bundle.watchlist
        self.t_step = bundle.thresholds["step_up"]
        self.t_block = bundle.thresholds["block"]
        self.audit = AuditTrail(audit_db or config.AUDIT_DB)
        self.state = BehaviourState()

    def score(self, txn: dict) -> dict:
        t0 = time.perf_counter()
        txn_id = str(txn.get("transaction_id") or uuid.uuid4())
        cust = pseudonymise(txn["nameOrig"])
        dest = pseudonymise(txn["nameDest"])
        row = {k: txn[k] for k in ["step", "type", *REQUIRED_NUMERIC]} | {"nameOrig": cust, "nameDest": dest}
        is_out = txn["type"] in OUTFLOW_TYPES
        hour_cnt, day_cum = self.state.peek(cust, txn["step"], float(txn["amount"])) if is_out else (0, 0.0)
        df = pd.DataFrame([row | {"hour_txn_count": hour_cnt, "day_cum_amount": day_cum}])
        X = build_feature_row(row, self.bundle.features)
        score = float(self.model.predict_proba(X)[:, 1][0])
        decisions, reasons, _ = decide(df, np.array([score]), self.t_step, self.t_block, self.watchlist)
        decision = str(decisions[0])
        reason_ids = [r for r in str(reasons[0]).split(";") if r]
        codes = self.explainer.top_reasons(X) if self.explainer and decision in ("step_up", "block") else []
        if is_out:
            self.state.commit(cust, txn["step"], float(txn["amount"]), blocked=decision == "block")
        audit_entry = self.audit.append("payment_decision", {
            "transaction_id": txn_id, "customer_ref": cust, "dest_ref": dest, "type": txn["type"],
            "amount": float(txn["amount"]), "step": txn["step"], "risk_score": round(score, 6),
            "decision": decision, "controls_fired": reason_ids,
            "reason_codes": [{"code": c["code"], "contribution": c["contribution"]} for c in codes],
            "model_version": self.bundle.model_version, "model_run_id": self.bundle.run_id,
            "model_sha": self.bundle.model_sha})
        return {
            "transaction_id": txn_id,
            "decision": decision,
            "risk_score": round(score, 6),
            "reasons": [{"control_id": r, "control": CONTROL_NAMES[r]} for r in reason_ids],
            "reason_codes": codes,
            "customer_ref": cust,
            "model_version": self.bundle.model_version,
            "audit": {"seq": audit_entry["seq"], "hash": audit_entry["hash"]},
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
