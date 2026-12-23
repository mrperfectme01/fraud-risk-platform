# Fraud model evaluation (out-of-time)

* **Data:** PaySim (Kaggle: ealaxi/paysim1)
* **Production model:** LightGBM, version `9d3749cfc7b9`, trained 2026-12-23T09:53:33+00:00, 667 trees, 15 features known at authorisation time
* **FP budgets (from `frp/config.py`):** step-up 1.00% of legit traffic, block 0.10%. Thresholds are chosen on the validation period and applied unchanged to the test period.
* **Reproduce:** `python -m frp.pipeline --steps train_fraud` (writes this file, `model_eval.json` and `figures/`)
* Generated 2026-12-23T09:53:38+00:00

## Data split (by `step`, no shuffling)

| Split | Steps | Rows | Frauds | Fraud rate |
|---|---|---|---|---|
| train | 1–323 | 4,453,834 | 3,643 | 0.082% |
| validation | 323–378 | 954,393 | 562 | 0.059% |
| test | 378–743 | 954,393 | 4,008 | 0.420% |

The fraud rate is not constant over time: in PaySim, legitimate volume falls sharply in the later steps while fraud continues at a similar hourly rate. Precision on the test period is therefore not directly comparable with the validation period.

## Class imbalance

Decisions use thresholds set at a fixed false-positive rate, so the model's scores don't need to be calibrated probabilities. Class weighting therefore only changes how strongly the trees focus on the rare fraud class while fitting. Three `scale_pos_weight` values were tried and the one with the best validation recall at the block budget was kept (ties: higher PR-AUC on the validation hard cases, then overall validation PR-AUC, then the smaller weight). Trees stop early on validation log-loss, weighted like the training objective: ranking metrics such as PR-AUC saturate on PaySim's validation period after the first tree, so they can't be used to decide when to stop.

| Candidate | scale_pos_weight | Trees (early stopping) | Val PR-AUC | Val hard-case PR-AUC | Val recall @ block budget |
|---|---|---|---|---|---|
| `1` **(chosen)** | 1.0 | 667 | 1.0000 | 1.0000 (n=5) | 100.00% |
| `sqrt` | 35.0 | 741 | 1.0000 | 1.0000 (n=5) | 100.00% |
| `ratio` | 1221.6 | 37 | 0.9583 | 0.1724 (n=5) | 100.00% |

## Main results (test period, 4,008 frauds)

Step-up budget 1.00%, block budget 0.10%; each model gets its own thresholds from validation.

| Model | ROC-AUC | PR-AUC | Precision @ step-up | Recall @ step-up | FPR @ step-up | Precision @ block | Recall @ block | FPR @ block |
|---|---|---|---|---|---|---|---|---|
| LightGBM (production) | 1.0000 | 0.9998 | 29.96% | 100.00% | 0.986% | 82.82% | 99.98% | 0.087% |
| HistGradientBoosting | 1.0000 | 0.9998 | 27.29% | 99.98% | 1.123% | 80.77% | 99.98% | 0.100% |
| Logistic regression | 1.0000 | 1.0000 | 32.09% | 100.00% | 0.892% | 88.30% | 100.00% | 0.056% |
| Benchmark: + post-payment balances (not deployable) | 1.0000 | 1.0000 | 29.24% | 100.00% | 1.021% | 83.31% | 100.00% | 0.084% |

The post-payment benchmark uses balances that only exist after the payment posts, so it can't be deployed; it's shown to make the leakage visible.

## Confusion matrices: production model, test period

**Step-up threshold** (2.64312e-07)

| | Not flagged | Flagged |
|---|---|---|
| Legit | 941,015 | 9,370 |
| Fraud | 0 | 4,008 |

**Block threshold** (4.74847e-06)

| | Not flagged | Flagged |
|---|---|---|
| Legit | 949,554 | 831 |
| Fraud | 1 | 4,007 |

## Hard cases: fraud that does not drain the full balance

97.16% of test-period fraud moves the account's exact available balance, which 0.000% of legitimate test transactions do. Overall scores are near-perfect for that reason, so the remaining **114 hard frauds** are evaluated separately, against all legitimate test transactions, at the same thresholds. Most of them are still separable by another simulator pattern (the per-transfer amount cap, or a zero-balance account): see [hard_case_breakdown.md](hard_case_breakdown.md).

| Model | Hard frauds | PR-AUC (hard) | Recall @ step-up | Recall @ block | Precision @ block |
|---|---|---|---|---|---|
| LightGBM (production) | 114 | 0.9889 | 100.00% | 99.12% | 11.97% |
| HistGradientBoosting | 114 | 0.9913 | 99.12% | 99.12% | 10.59% |
| Logistic regression | 114 | 0.9968 | 100.00% | 100.00% | 17.67% |
| Benchmark: + post-payment balances (not deployable) | 114 | 0.9863 | 100.00% | 100.00% | 12.43% |

## Ablation: without the full-balance-drain giveaway

* **No drain features:** removes `orig_drained` and `amount_to_balance`, the features that encode amount == balance directly. Rule C02 (full-balance drain) is also switched off in the decision engine.
* **No drain features, no origin balance:** also removes `oldbalanceOrg` and `orig_zero_balance_pre`, so the model can't reconstruct the drain from the raw amount and balance.

| Feature set | PR-AUC | Recall @ step-up | Recall @ block | Precision @ block | Hard recall @ block | Hard PR-AUC |
|---|---|---|---|---|---|---|
| Full (production) | 0.9998 | 100.00% | 99.98% | 82.82% | 99.12% | 0.9889 |
| No drain features | 0.9535 | 99.68% | 92.91% | 77.29% | 99.12% | 0.9231 |
| No drain features, no origin balance | 0.6045 | 79.09% | 50.80% | 64.84% | 65.79% | 0.4218 |

## Decision engine (model + RBI-mapped rules), test period

| Engine | Fraud intercepted (step-up or block) | Fraud blocked | Hard fraud intercepted | False-decline rate | Step-up friction on legit | Fraud value allowed |
|---|---|---|---|---|---|---|
| Production (all controls) | 100.00% | 99.98% | 100.00% | 0.087% | 1.557% | 0 of 6,323,422,139 |
| Ablation: no drain features, C02 off | 99.68% | 92.91% | 99.12% | 0.115% | 1.486% | 2,496,906 of 6,323,422,139 |

Per-control results: `control_effectiveness.csv`. Feature importance: `fraud_feature_importance.csv`.

## Scoring latency (production model)

Single-row `predict_proba`, as the API calls it, over 300 test rows on the training machine: p50 2.16 ms, p95 3.10 ms. Model inference only; API overhead is measured in the load test.

## Figures

![pr_curves_test.png](figures/pr_curves_test.png)
![confusion_matrices_lightgbm.png](figures/confusion_matrices_lightgbm.png)
![score_distribution.png](figures/score_distribution.png)
![ablation_recall.png](figures/ablation_recall.png)
![feature_importance.png](figures/feature_importance.png)

## Limitations

* PaySim is simulated, and its fraud follows a few mechanical patterns; real-world fraud models score far lower.
* Early stopping and threshold selection both use the validation period; the test period is untouched.
* Velocity rules rarely fire on PaySim because customer IDs seldom repeat.
