# Digital Payments Fraud Risk & Customer 360 Analytics Platform

An end-to-end analytics platform for digital payments:

1. **Fraud analytics:** SQL and Python profiling of mobile-payment fraud (PaySim, 6.36M transactions), with identifiers pseudonymised in line with the DPDP Act, 2023.
2. **Real-time fraud decisions:** a scikit-learn risk model whose thresholds are tuned to fixed false-positive budgets, served by a Flask REST API that returns **allow / step_up / block**.
3. **Risk & compliance:** rule-based controls mapped to the RBI Master Direction on Digital Payment Security Controls, with every decision written to a **SHA-256 hash-chained, append-only audit trail**.
4. **Customer 360:** a cross-sell propensity model on UCI Bank Marketing (45,211 customers) that ranks next-best-offer leads for relationship managers.
5. **KPIs:** Power BI tables and DAX for fraud loss, false-decline rate and campaign conversion.

![Fraud Risk Overview](docs/images/01_fraud_overview.png)

<details>
<summary>More dashboard pages: Fraud Patterns, Controls & Compliance, Customer 360</summary>

![Fraud Patterns](docs/images/02_fraud_patterns.png)
![Controls & Compliance](docs/images/03_controls_compliance.png)
![Customer 360](docs/images/04_customer360.png)
</details>

```
raw CSV ──► prepare (HMAC pseudonymise, minimise) ──► parquet ──┬─► SQLite + SQL profiling ──► reports/sql
                                                                ├─► fraud model + thresholds ──► models/ ──► Flask API ──► audit chain
                                                                ├─► propensity model ──► RM lead list
                                                                └─► Power BI tables (powerbi/data) + measures.dax
```

## Quick start (Windows PowerShell)

```powershell
cd fraud-risk-platform
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
$env:FRP_PII_SALT = "<long-random-secret>"      # pseudonymisation key; keep it out of the repo
```

### Get the data
* **UCI Bank Marketing** downloads automatically (public).
* **PaySim** is on Kaggle and needs a free account:
  1. kaggle.com → Settings → *Create New API Token*, then save `kaggle.json` to `%USERPROFILE%\.kaggle\`
  2. `.\.venv\Scripts\pip install kaggle` and then `.\.venv\Scripts\python -m frp.download --paysim`

  Alternatively, download https://www.kaggle.com/datasets/ealaxi/paysim1 manually and put the CSV in `data/raw/`.

### Run
```powershell
.\.venv\Scripts\python -m frp.pipeline                     # real PaySim (6,362,620 rows): ~10-20 min
.\.venv\Scripts\python -m frp.pipeline --synthetic 500000  # no Kaggle: PaySim-schema synthetic data, ~1-2 min
.\.venv\Scripts\python -m pytest -q                        # 9 tests
.\.venv\Scripts\python -m frp.api                          # API on http://127.0.0.1:5000
.\.venv\Scripts\python scripts\simulate_traffic.py --url http://127.0.0.1:5000   # replay test-period traffic
```
Every report records its data source (real or synthetic) at the top.

## API

`POST /v1/score`
```json
{"step": 500, "type": "TRANSFER", "amount": 181000.0,
 "nameOrig": "C840083671", "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0,
 "nameDest": "C38997010", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
```
`newbalanceOrig` / `newbalanceDest` are optional. They're accepted for PaySim compatibility but not used for decisions.
Response:
```json
{"decision": "block", "risk_score": 0.921359,
 "reasons": [{"control_id": "C02", "control": "Full-balance drain"},
             {"control_id": "M01", "control": "ML risk score: step-up band"},
             {"control_id": "M02", "control": "ML risk score: block band"}],
 "customer_ref": "Cd39421be13508f63", "model_version": "74d0185e9a3a",
 "audit": {"seq": 1, "hash": "22f902f9..."}, "transaction_id": "...", "latency_ms": 43.3}
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/score` | validate → pseudonymise IDs → features → model → rules → decision → audit append |
| `GET /v1/controls` | control catalogue with RBI mapping |
| `GET /v1/audit/verify` | recompute the whole hash chain (HTTP 409 if broken) |
| `POST /v1/audit/anchor` | publish the head hash outside the DB |
| `GET /health` | model version, thresholds, FPR budgets |

## How each part works

### Fraud model: recall at a fixed false-positive budget
* Out-of-time split on `step` (70/15/15), so the model always scores a later period than it was trained on.
* **Pre-transaction features only:** amount, balances before the payment, amount-to-balance ratio, full-balance drain flag, zero-balance flags, merchant destination, hour of day and transaction type. Post-payment balances (`newbalanceOrig/Dest`) don't exist at decision time and leak the label in PaySim, so they appear only in a labelled, non-deployable benchmark.
* `HistGradientBoostingClassifier` is compared against a logistic-regression baseline.
* **Threshold tuning:** on the validation period, choose the score threshold that challenges at most **1%** of legitimate transactions (step-up) and blocks at most **0.1%** (block). Then report fraud recall at those thresholds on the untouched test period. Budgets are set in `frp/config.py` or with the `FRP_FPR_*` env vars.

### Controls mapped to the RBI Master Direction (2021)

| ID | Control | Action | Direction area |
|---|---|---|---|
| C01 | High-value outflow | step-up | Authentication framework: risk-based additional factor |
| C02 | Full-balance drain | step-up | Fraud risk management: unusual-behaviour monitoring |
| C03 / C04 | Hourly velocity (soft / hard) | step-up / block | Fraud risk management: velocity checks |
| C05 | Daily cumulative limit | step-up | Fraud risk management: transaction limits |
| C06 | Mule-account watchlist | step-up | Fraud risk management: negative lists |
| M01 / M02 | ML score bands | step-up / block | Fraud risk management: risk-based monitoring |
| A01 | Hash-chained decision log | log | Generic security controls: audit trails |
| A02 | Pseudonymised identifiers | log | Data security (+ DPDP Act) |

The decision is the most severe action among the controls that fire. `reports/control_effectiveness.csv` gives each control's hits, precision, fraud recall and legit-hit rate on the test period. The mapping cites subject areas of the Direction; check paragraph numbers against the published text before quoting them formally.

### Tamper-evident audit trail (`frp/audit.py`)
`hash = SHA-256(seq | ts | event_type | canonical_json(payload) | prev_hash)`.
* SQLite triggers reject UPDATE and DELETE.
* Editing any row (after dropping the triggers) breaks the chain from that row onward.
* Rebuilding the whole chain is caught by comparing against externally anchored head hashes.
* Payloads hold only pseudonymised IDs.
* Tests demonstrate all three tamper cases.

### DPDP Act, 2023 alignment (`frp/privacy.py`)
* Customer and account IDs become keyed **HMAC-SHA256** tokens at ingestion; raw IDs are never written to processed data, logs, the API response or exports.
* Data minimisation: `duration` is dropped from the bank data, and only the needed fields are kept.
* Each run writes a processing record (purpose, fields masked, dropped and retained) to `reports/privacy/`.
* Lead lists show age as a band.

### Cross-sell propensity (`frp/propensity.py`)
* Target: term-deposit subscription.
* `duration` is removed because it causes leakage.
* Logistic regression and gradient boosting are compared with 5-fold CV; the winner is evaluated on a 20% hold-out.
* Every customer receives an **out-of-fold** score, so no customer is scored by a model that saw them. Customers are ranked and split into deciles and Hot / Warm / Cold tiers.
* Output: `reports/rm_top_1000_leads.csv`, `reports/propensity_model_card.md`.

### Power BI dashboard
`powerbi/FraudRisk360.pbip` is a ready-made Power BI Project, generated by `powerbi/build_pbip.py`. It contains 11 tables, 22 DAX measures and 4 pages: Fraud Risk Overview, Fraud Patterns (SQL), Controls & Compliance, and Customer 360 & Cross-sell. Open it in Power BI Desktop and click **Refresh**. Details and expected KPI values are in `powerbi/README.md`.

## Results (full PaySim, 6,362,620 transactions; UCI Bank Marketing, 45,211 customers)

Out-of-time test period: 954,393 transactions, 4,008 frauds.

| Metric | Value |
|---|---|
| Fraud recall @ 1% / 0.1% false-positive budget | 99.98% / 99.98% |
| Decision engine: fraud value blocked | 6.32 bn of 6.32 bn (loss 0.40 m) |
| Decision engine: false-decline rate / step-up friction | 0.10% / 1.68% |
| API replay of 1,000 test transactions | 100/100 fraud blocked, 0/900 legit blocked, audit chain valid |
| Propensity hold-out ROC-AUC | 0.805 (CV-selected gradient boosting vs 0.764 logistic) |
| Propensity top-decile lift / top-20% capture | 4.48× / 63.3% of conversions from 20% of calls |

### Key findings (read before quoting the fraud numbers)
* **PaySim fraud is mechanical.** 97.6% of frauds move the account's *exact* full balance, and no genuine TRANSFER/CASH_OUT does. Of the 195 frauds that don't, 145 are exactly 10,000,000 (the simulator's per-transfer cap) and 41 come from zero-balance accounts. Near-perfect scores are therefore a property of the simulator: any sensible model, or the single drain rule C02 (97.2% recall), gets there.
* **Leakage was found and removed.** Post-payment balances look predictive (only 0.5% of frauds show a balance-arithmetic mismatch, against 90.6% of genuine transfers), but they don't exist when a real-time decision is made. The deployed model excludes them; the benchmark in the model card shows the leaky result for comparison.
* **Control review.** `control_effectiveness.csv` shows the mule-watchlist control (C06) has 0.3% precision on PaySim, because destination accounts are shared with genuine payers. It adds most of the step-up friction (1.68% vs a 1.0% model budget), so the evidence supports retiring or tightening it.
* Expect much lower numbers on real bank data; the pipeline, threshold method and controls carry over unchanged.

## Limitations
* PaySim is simulated, and its fraud follows a few fixed patterns (see Key findings).
* The PaySim CSV used here was a public mirror (Hugging Face) of the Kaggle file (`ealaxi/paysim1`), verified by row count (6,362,620), fraud count (8,213) and flagged count (16).
* Velocity rules rarely fire on PaySim because customer IDs seldom repeat; they matter in live traffic. In production the in-memory behaviour state would move to Redis.
* The audit chain detects tampering but doesn't prevent it. In production, anchor head hashes to WORM storage or a SIEM.
* Bank Marketing has a single product (term deposit), so "next-best-offer" is propensity-ranked for that product.

## Layout
```
frp/            config, privacy, data_sources, download, prepare, sql_profile, features,
                controls, train_fraud, propensity, scoring, audit, api, powerbi_export, pipeline
sql/            fraud_profiling.sql
scripts/        simulate_traffic.py
tests/          privacy/audit tamper tests, threshold, rules, API end-to-end
powerbi/        measures.dax, README.md, data/ (generated)
reports/        model cards, SQL outputs, control effectiveness, privacy records (generated)
```
