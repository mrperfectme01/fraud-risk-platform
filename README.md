# Digital Payments Fraud Risk & Customer 360 Analytics Platform

An end-to-end analytics platform for digital payments:

1. **Fraud analytics:** SQL and Python profiling of mobile-payment fraud (PaySim, 6.36M transactions), with identifiers pseudonymised in line with the DPDP Act, 2023.
2. **Real-time fraud decisions:** a LightGBM risk model, validated out-of-time, whose thresholds are tuned to fixed false-positive budgets, served by a FastAPI service that loads the production model from an **MLflow model registry** and returns **allow / step_up / block**, with the **top 3 SHAP reason codes** for every step-up or block.
3. **Risk & compliance:** rule-based controls mapped to the RBI Master Direction on Digital Payment Security Controls, with every decision written to a **SHA-256 hash-chained, append-only audit trail**.
4. **Customer 360:** a cross-sell propensity model on UCI Bank Marketing (45,211 customers) that ranks next-best-offer leads for relationship managers.
5. **KPIs:** Power BI tables and DAX for fraud loss, false-decline rate and campaign conversion.

![Fraud Risk Overview](docs/images/01_fraud_overview.png)

_Dashboard screenshots were taken on 2026-12-13 with the previous HistGradientBoosting model; the live numbers are in Results below._

<details>
<summary>More dashboard pages: Fraud Patterns, Controls & Compliance, Customer 360</summary>

![Fraud Patterns](docs/images/02_fraud_patterns.png)
![Controls & Compliance](docs/images/03_controls_compliance.png)
![Customer 360](docs/images/04_customer360.png)
</details>

```
raw CSV ──► prepare (HMAC pseudonymise, minimise) ──► parquet ──┬─► SQLite + SQL profiling ──► reports/sql
                                                                ├─► fraud model + thresholds ──► MLflow registry ──► FastAPI ──► audit chain
                                                                ├─► propensity model ──► RM lead list
                                                                └─► Power BI tables (powerbi/data) + measures.dax
```

## Quick start (Windows PowerShell)

```powershell
cd fraud-risk-platform
py -3.12 -m venv .venv                         # Python 3.12
.\.venv\Scripts\pip install -r requirements.txt
# Pseudonymisation key: at least 32 random characters, kept outside the repo. The API refuses to start without it.
$b = New-Object byte[] 48; [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
[Environment]::SetEnvironmentVariable("FRP_PII_SALT", [Convert]::ToBase64String($b), "User")   # then reopen the terminal
docker compose up -d mlflow                     # MLflow tracking server + model registry on http://localhost:5000
```

### Get the data
* **UCI Bank Marketing** downloads automatically (public).
* **PaySim** is on Kaggle and needs a free account:
  1. kaggle.com → Settings → *Create New API Token*, then save `kaggle.json` to `%USERPROFILE%\.kaggle\`
  2. `.\.venv\Scripts\pip install kaggle` and then `.\.venv\Scripts\python -m frp.download --paysim`

  Alternatively, download https://www.kaggle.com/datasets/ealaxi/paysim1 manually and put the CSV in `data/raw/`.

### Run
```powershell
.\.venv\Scripts\python -m frp.pipeline                     # real PaySim; logs and registers the model in MLflow
.\.venv\Scripts\python -m frp.pipeline --synthetic 500000  # no Kaggle: PaySim-schema synthetic data, ~1-2 min
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m frp.registry status              # registered versions; which one is production
.\.venv\Scripts\python -m frp.explain                      # SHAP summary plots, reason-code examples, latency -> reports/
.\.venv\Scripts\python -m frp.monitor                      # drift -> retrain -> promote cycle -> reports/drift/
.\.venv\Scripts\python -m frp.loadtest                     # Locust at 1/5/10/25/50 users -> reports/load_test.md
.\.venv\Scripts\python -m frp.api                          # API on http://127.0.0.1:8000 (interactive docs at /docs)
.\.venv\Scripts\python scripts\simulate_traffic.py --url http://127.0.0.1:8000   # replay test-period traffic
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
`reasons` lists the controls that fired; `reason_codes` lists the model features that pushed the score up (empty for `allow`).
Response:
```json
{"decision": "block", "risk_score": <0-1>,
 "reasons": [{"control_id": "C02", "control": "Full-balance drain"},
             {"control_id": "M01", "control": "ML risk score: step-up band"},
             {"control_id": "M02", "control": "ML risk score: block band"}],
 "reason_codes": [{"code": "orig_drained", "description": "Payment empties the sender's entire balance",
                   "value": 1.0, "contribution": <log-odds>},
                  {"code": "amount", "description": "Payment amount: 181,000.00", "value": 181000.0, "contribution": <log-odds>},
                  ...],
 "customer_ref": "Cd39421be13508f63", "model_version": "fraud-risk-lgbm/<registry version>",
 "audit": {"seq": <n>, "hash": "<sha-256>"}, "transaction_id": "...", "latency_ms": <ms>}
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/score` | validate → pseudonymise IDs → features → model → rules → decision → SHAP reason codes (step-up / block) → audit append |
| `GET /v1/controls` | control catalogue with RBI mapping |
| `GET /v1/audit/verify` | recompute the whole hash chain (HTTP 409 if broken) |
| `POST /v1/audit/anchor` | publish the head hash outside the DB |
| `GET /health` | served registry version and MLflow run, thresholds, FPR budgets |

## How each part works

### Fraud model: recall at a fixed false-positive budget
* Out-of-time split on `step` (70/15/15), so the model always scores a later period than it was trained on.
* **Pre-transaction features only:** amount, balances before the payment, amount-to-balance ratio, full-balance drain flag, zero-balance flags, merchant destination, hour of day and transaction type. Post-payment balances (`newbalanceOrig/Dest`) don't exist at decision time and leak the label in PaySim, so they appear only in a labelled, non-deployable benchmark.
* **LightGBM** is the production model, compared against HistGradientBoosting and logistic regression. Class imbalance is handled with `scale_pos_weight`, chosen on validation (see `reports/model_eval.md`).
* Because PaySim fraud almost always drains the full balance, results are also reported on the **hard cases** (fraud that doesn't) and for **ablations** with the drain features removed.
* **Threshold tuning:** on the validation period, choose the score threshold that challenges at most **1%** of legitimate transactions (step-up) and blocks at most **0.1%** (block). Then report fraud recall at those thresholds on the untouched test period. Budgets are set in `frp/config.py` or with the `FRP_FPR_*` env vars.

### Experiment tracking and model registry (`frp/registry.py`)
* Every training run is logged to MLflow: parameters, headline metrics, `model_eval.md`, plots, the decision config (thresholds, features, mule watchlist) and the LightGBM model.
* The model is registered as `fraud-risk-lgbm`. The first version becomes `production`; later versions stay candidates until promoted. MLflow *aliases* are used because the old "Production" stage is deprecated.
* The API loads the version carrying the `production` alias at startup. Every audit record stores that registry version and its MLflow run ID, and every promotion is written to the audit trail.
* Rollback: `python -m frp.registry promote --version <previous> --reason "..."`, then restart the API.
* The pseudonymisation key is never logged to MLflow; a test checks this.

### Explainability: SHAP reason codes (`frp/explain.py`)
* For every step-up or block, `shap.TreeExplainer` computes each feature's contribution to the model's log-odds, and the API returns the three that push the score up most, each with a plain-English description (for example, "Payment empties the sender's entire balance").
* The audit record stores the reason codes and their contributions, but not the feature values, keeping the log minimal.
* Allowed transactions skip the explanation, so they pay no extra latency. A decision made only by a rule may have fewer than three codes when the model score itself is low.
* `python -m frp.explain` writes the global SHAP summary plot, importance table, real examples and the measured latency to `reports/explainability.md`. The additivity check (base value + contributions = model log-odds) is part of the report and the tests.

### Drift monitoring and automated retraining (`frp/monitor.py`)
* `python -m frp.monitor` runs the whole cycle in one command. The PaySim periods after the original validation window are replayed as production batches (72 simulated hours each, configurable).
* **Drift:** Evidently compares each batch with the production model's own training window: data drift on every model feature (Wasserstein distance for numeric features, Jensen-Shannon for yes/no features) and prediction drift on the model's log-odds. HTML reports go to `reports/drift/`.
* **Retrain trigger:** at least 30% of features drifted, or prediction drift (both thresholds are in `frp/config.py` and can be set with `FRP_DRIFT_SHARE` / `FRP_PRED_DRIFT`).
* **Challenger:** LightGBM with the production settings, trained on all labelled history before the batch; the last 15% of that history (by time) sets early stopping and the FPR-budget thresholds. Nothing from the batch itself is used.
* **Promotion rule:** champion and challenger are scored on the batch (the newest period) at the same 0.1% false-positive rate. The challenger is promoted only if its recall is higher, its precision is not lower and its p95 single-row latency is at most 20% worse (measured interleaved on the same rows).
* **Logging:** every decision, promoted or rejected, is written to the audit trail (`promotion_decision`), tagged on the MLflow model version and appended to `reports/drift/promotion_log.jsonl`. A promotion moves the `production` alias and is also audited as `model_promotion`; restart the API to serve it.
* `--no-promote` runs the same cycle without moving production.

### Load testing (`loadtest/locustfile.py`, `frp/loadtest.py`)
* `python -m frp.loadtest` starts the API (one uvicorn process, access log off) with its own audit trail, then runs Locust at 1, 5, 10, 25 and 50 concurrent users for 60 s each. Each user sends random test-period PaySim transactions back to back.
* It records requests/s, p50/p95/p99 latency and error rate per level, plus the machine and settings, in `reports/load_test.md`.
* After the run it re-verifies the audit chain and checks that every successful request added an audit entry.
* `--host http://...` runs the same levels against an API you started yourself; the locustfile also works with Locust's own web UI.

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

<!-- RESULTS:START -->
## Results

_Generated by `python -m frp.readme_results` from the files in `reports/`; don't edit by hand._

Fraud: LightGBM model `9d3749cfc7b9`, out-of-time test period (steps 378–743, 954,393 transactions, 4,008 frauds).

| Metric | Value |
|---|---|
| PR-AUC (all fraud) | 0.9998 |
| Precision / recall at the 1.0% step-up budget | 29.96% / 100.00% |
| Precision / recall at the 0.1% block budget | 82.82% / 99.98% |
| Hard cases (114 frauds that don't drain the full balance): recall at block budget | 99.12% |
| Ablation, no drain features: recall at block budget (all / hard) | 92.91% / 99.12% |
| **Ablation, no drain features and no origin balance: recall at block budget (all / hard)** | **50.80% / 65.79%** |
| Decision engine: false-decline rate / step-up friction on legit | 0.087% / 1.557% |
| Model scoring latency, single row (p50 / p95) | 2.16 ms / 3.10 ms |
| Hard cases by pattern: caught at block budget | exactly at the 10,000,000 cap: 98/98; from a zero-balance account: 13/13; neither pattern: 2/3 |
| SHAP reason codes: latency added per step-up / block decision (p50 / p95 / p99) | 7.19 / 8.15 / 8.95 ms (model scoring alone: 1.29 / 2.82 / 3.38 ms; power: mains (plugged in)) |
| API replay of 1,000 test transactions (fraud-risk-lgbm/1, http) | 100/100 fraud blocked, 1/900 legit blocked, audit chain valid |
| Cross-sell propensity: hold-out ROC-AUC | 0.805 (gbm; CV ROC-AUC logreg 0.764, gbm 0.797) |
| Cross-sell: top-decile lift / conversions captured by top 20% | 4.48x / 63.3% |

Full details: [model_eval.md](reports/model_eval.md) (model comparison, confusion matrices, hard cases, ablations, plots), [explainability.md](reports/explainability.md) (SHAP reason codes, global importance, latency), [control_effectiveness.csv](reports/control_effectiveness.csv), [propensity_model_card.md](reports/propensity_model_card.md).

### Load test (`POST /v1/score`)

| Users (requests in flight) | Requests/s | p50 ms | p95 ms | p99 ms | Error rate |
|---|---|---|---|---|---|
| 1 | 128.7 | 7 | 10 | 13 | 0.00% |
| 5 | 162.9 | 29 | 43 | 52 | 0.00% |
| 10 | 141.2 | 69 | 94 | 120 | 0.00% |
| 25 | 114.2 | 210 | 310 | 400 | 0.00% |
| 50 | 103.3 | 480 | 780 | 920 | 0.00% |

Locust, 60 s per level, model `fraud-risk-lgbm/1`; API: uvicorn, 1 process, 1 worker, access log off; scoring runs in the threadpool; audit trail in SQLite (WAL). Audit trail: 38,371 entries for 38,371 successful requests, chain valid. Machine: 13th Gen Intel(R) Core(TM) i5-1340P, 16 logical CPUs, 15.6 GB RAM, Windows 11 (10.0.26300), Python 3.12.1, power: mains (plugged in). Details: [load_test.md](reports/load_test.md).

Before the single-row feature path and the reused audit connection ([load_test_baseline.md](reports/load_test_baseline.md), same machine and settings): 1 user p50 / p95 / p99 25 / 28 / 33 ms (now 7 / 10 / 13 ms); peak 48.9 requests/s (now 162.9).

### Drift monitoring and retraining

`python -m frp.monitor` replayed 5 later periods of about 72 simulated hours as production (fraud rate 0.14%–1.33% per batch). At most 7% of features drifted in any batch; 2 batches triggered a retrain (0 on data drift, 2 on prediction drift only). 0 of 2 challengers passed the promotion rule. Production stayed `fraud-risk-lgbm/1`. Per-batch drift, every promotion decision and how to open the HTML reports: [drift_summary.md](reports/drift/drift_summary.md).

### Key findings (read before quoting the fraud numbers)
* **PaySim fraud is mechanical.** 97.6% of all 8,213 frauds move the account's *exact* full balance; 0 genuine TRANSFER/CASH_OUT payments do. Of the 195 frauds that don't, 145 are exactly 10,000,000 (the simulator's per-transfer cap) and 41 come from zero-balance accounts. Near-perfect overall scores are a property of the simulator, which is why the stricter ablation row above is the meaningful one. Even the non-drain 'hard' cases are mostly separable by the amount cap or a zero-balance origin ([hard_case_breakdown.md](reports/hard_case_breakdown.md)).
* **Leakage was found and removed.** Post-payment balances look predictive (a balance-arithmetic mismatch in 0.5% of fraud against 90.5% of genuine transfers), but they don't exist when a real-time decision is made. The deployed model excludes them; `model_eval.md` shows the leaky benchmark for comparison.
* **Control review.** The mule-watchlist control (C06) has 0.29% precision and hits 0.436% of legitimate test traffic, so the evidence supports retiring or tightening it.
* Expect much lower numbers on real bank data; the pipeline, threshold method and controls carry over.
<!-- RESULTS:END -->

## Limitations
* PaySim is simulated, and its fraud follows a few fixed patterns (see Key findings).
* The PaySim CSV used here was a public mirror (Hugging Face) of the Kaggle file (`ealaxi/paysim1`), verified by row count (6,362,620), fraud count (8,213) and flagged count (16).
* Velocity rules rarely fire on PaySim because customer IDs seldom repeat; they matter in live traffic.
* **Velocity and daily-limit counters live in API memory, so they reset when the API restarts.** In production they would move to a shared store such as Redis.
* One API process tops out at the throughput in the load-test table, because Python runs the scoring one request at a time. More worker processes would need the velocity counters in a shared store first; otherwise each worker would count separately.
* The retraining cycle assumes a batch's fraud labels are known when the batch ends. Real fraud labels arrive late (chargebacks, customer reports), so a live system would wait for labels to mature before comparing models.
* The audit chain detects tampering but doesn't prevent it. In production, anchor head hashes to WORM storage or a SIEM.
* Bank Marketing has a single product (term deposit), so "next-best-offer" is propensity-ranked for that product.

## Layout
```
frp/            config, privacy, data_sources, download, prepare, sql_profile, features,
                controls, train_fraud, model_eval, hard_cases, explain, monitor, loadtest, machine, readme_results,
                registry, propensity,
                scoring, audit, api,
                powerbi_export, pipeline
sql/            fraud_profiling.sql
scripts/        simulate_traffic.py
loadtest/       locustfile.py
tests/          privacy/audit tamper tests, threshold, rules, API end-to-end
powerbi/        measures.dax, README.md, data/ (generated)
reports/        model_eval.md, explainability.md + figures, SQL outputs, control effectiveness, privacy records (generated)
```
