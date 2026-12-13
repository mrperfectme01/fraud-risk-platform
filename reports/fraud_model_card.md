# Fraud-Risk Scoring Model: Model Card

* **Data source:** PaySim (Kaggle: ealaxi/paysim1)
* **Model version:** `db5346c4db2c`, trained 2026-12-13T07:41:20+00:00
* **Algorithm:** HistGradientBoostingClassifier on 15 engineered features, all known at authorisation time (before the payment posts)
* **Split:** out-of-time on `step`: train 4,453,834 / validation 954,393 / test 954,393 rows

## Test-period performance

| Model | ROC-AUC | PR-AUC | Fraud recall @ 1.00% FPR | Precision @ that FPR |
|---|---|---|---|---|
| Gradient boosting | 1.0000 | 0.9998 | 99.98% | 27.29% |
| Logistic regression (baseline) | 1.0000 | 1.0000 | 100.00% | 32.09% |
| *Benchmark: + post-transaction balances (not deployable)* | 1.0000 | 0.9999 | 100.00% | 27.27% |

**Why the benchmark is excluded:** `newbalanceOrig` / `newbalanceDest` are balances *after* the payment posts, so
they do not exist when a real-time decision is made. In PaySim they also encode how the simulator books fraud
versus legitimate payments (balance arithmetic is consistent for almost all fraud and inconsistent for most
legit transfers), which inflates scores to near-perfect. The deployed model uses pre-transaction data only.

## Hard cases: fraud that does not drain the full balance

97.16% of test-period fraud moves the customer's *exact* available balance, a pattern seen in
0.00% of legitimate test transactions, so a single drain rule (C02) separates it almost perfectly.
That is why overall scores are near-perfect. The meaningful test of the model is the remaining
**114 frauds (2.84%)** that do not follow that pattern:

| Band | Recall on hard cases |
|---|---|
| Step-up (1.00% FPR) | **99.12%** |
| Block (0.10% FPR) | **99.12%** |

Thresholds (chosen on validation, applied unchanged to test):

| Band | FPR budget | Threshold | Test recall | Test FPR | Fraud value caught |
|---|---|---|---|---|---|
| Step-up | 1.00% | 0.0000 | 99.98% | 1.12% | 99.99% |
| Block | 0.10% | 0.0001 | 99.98% | 0.10% | 99.99% |

## Full decision engine (model + RBI-mapped rules), test period

* Decisions: {'allow': 933436, 'step_up': 15996, 'block': 4961}
* Fraud intercepted (step-up or block): **99.98%**; blocked outright: 99.98%
* False-decline rate (legit blocked): **0.10%**; step-up friction on legit: 1.68%
* Fraud value: total 6,323,422,139; blocked 6,323,023,094; challenged 0; **allowed (loss) 399,045**

Per-control results: `reports/control_effectiveness.csv`. Feature importance: `reports/fraud_feature_importance.csv`.

## Limitations

* PaySim is simulated, and its fraud is concentrated in a few mechanical patterns (e.g. TRANSFER/CASH_OUT
  draining the full balance), so even pre-transaction scores are higher than real-world fraud models achieve.
* Rule velocity checks rarely fire on PaySim because customer IDs seldom repeat; they matter in live traffic.
* Thresholds should be re-tuned on recent data and monitored for drift (score distribution, FPR, recall).
