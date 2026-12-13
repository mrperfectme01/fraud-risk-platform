"""Write Power BI-ready tables to powerbi/data/ (see powerbi/README.md for the model and DAX)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config


def run() -> None:
    out = config.POWERBI_DATA
    out.mkdir(parents=True, exist_ok=True)

    f = pd.read_parquet(config.FRAUD_TEST_SCORED)
    f = f.rename(columns={"nameOrig": "customer_ref", "isFraud": "is_fraud"}).drop(columns=["nameDest"])
    f.insert(0, "txn_key", np.arange(1, len(f) + 1))
    f["day"] = f["step"] // 24 + 1
    f["hour_of_day"] = f["step"] % 24
    fraud = f["is_fraud"] == 1
    f["outcome"] = np.select(
        [fraud & (f["decision"] == "block"), fraud & (f["decision"] == "step_up"), fraud,
         f["decision"] == "block", f["decision"] == "step_up"],
        ["Fraud blocked", "Fraud challenged", "Fraud missed", "Legit declined", "Legit challenged"],
        "Legit allowed")
    f.to_csv(out / "fact_fraud_decisions.csv", index=False)

    g = f.assign(legit=~fraud,
                 fraud_amount=np.where(fraud, f["amount"], 0.0),
                 fraud_loss=np.where(fraud & (f["decision"] == "allow"), f["amount"], 0.0),
                 fraud_prevented=np.where(fraud & (f["decision"] == "block"), f["amount"], 0.0),
                 fraud_challenged=np.where(fraud & (f["decision"] == "step_up"), f["amount"], 0.0),
                 legit_declined=~fraud & (f["decision"] == "block"),
                 legit_challenged=~fraud & (f["decision"] == "step_up"))
    daily = g.groupby("day").agg(
        txns=("txn_key", "size"), fraud_txns=("is_fraud", "sum"), legit_txns=("legit", "sum"),
        fraud_amount=("fraud_amount", "sum"), fraud_loss=("fraud_loss", "sum"),
        fraud_prevented=("fraud_prevented", "sum"), fraud_challenged=("fraud_challenged", "sum"),
        legit_declined=("legit_declined", "sum"), legit_challenged=("legit_challenged", "sum")).reset_index()
    daily["false_decline_rate"] = daily["legit_declined"] / daily["legit_txns"].clip(lower=1)
    daily["fraud_loss_rate_bps"] = 10_000 * daily["fraud_loss"] / g.groupby("day")["amount"].sum().to_numpy()
    daily.to_csv(out / "fraud_kpi_daily.csv", index=False)

    pd.read_csv(config.REPORTS / "control_effectiveness.csv").to_csv(out / "control_effectiveness.csv", index=False)

    leads = pd.read_parquet(config.LEADS_SCORED)
    leads.to_csv(out / "fact_leads.csv", index=False)
    lift = pd.read_csv(config.REPORTS / "propensity_lift_holdout.csv")
    lift.to_csv(out / "campaign_lift.csv", index=False)

    fm = json.loads((config.MODEL_DIR / "fraud_model_meta.json").read_text())
    pm = json.loads((config.MODEL_DIR / "propensity_meta.json").read_text())
    e = fm["metrics"]["decision_engine"]
    rows = [
        ("Fraud", "ROC-AUC", fm["metrics"]["gbm"]["roc_auc"]),
        ("Fraud", "PR-AUC", fm["metrics"]["gbm"]["pr_auc"]),
        ("Fraud", "Recall @ step-up FPR budget", fm["metrics"]["gbm"]["at_step_up_budget"]["recall"]),
        ("Fraud", "Recall @ block FPR budget", fm["metrics"]["gbm"]["at_block_budget"]["recall"]),
        ("Fraud", "Engine fraud interception rate", e["fraud_recall_any_intervention"]),
        ("Fraud", "Engine false-decline rate", e["false_decline_rate"]),
        ("Fraud", "Engine step-up friction rate", e["step_up_friction_rate"]),
        ("Propensity", "Hold-out ROC-AUC", pm["holdout_roc_auc"]),
        ("Propensity", "Top-decile lift", pm["holdout_top_decile_lift"]),
        ("Propensity", "Base conversion rate", pm["base_conversion_rate"]),
    ]
    pd.DataFrame(rows, columns=["model", "metric", "value"]).to_csv(out / "model_metrics.csv", index=False)
    print(f"[powerbi] {len(list(out.glob('*.csv')))} tables written to {out}")
