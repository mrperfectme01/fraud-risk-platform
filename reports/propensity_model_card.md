# Cross-Sell Propensity Model: Model Card

* **Data:** UCI Bank Marketing (bank-full), 45,211 customers; target = term-deposit subscription
* **Leakage control:** `duration` (call length) dropped; it is known only after the outcome
* **Selected model:** gbm (by 5-fold CV PR-AUC: {"logreg": 0.3975, "gbm": 0.4422})
* **Hold-out (20%):** ROC-AUC 0.8050, PR-AUC 0.4673, base conversion 11.7%

## Hold-out gains table

| Decile | Customers | Conversions | Conversion rate | Lift | Cumulative conversions captured |
|---|---|---|---|---|---|
| 1 | 905 | 474 | 52.4% | 4.48x | 44.8% |
| 2 | 904 | 196 | 21.7% | 1.85x | 63.3% |
| 3 | 904 | 91 | 10.1% | 0.86x | 71.9% |
| 4 | 905 | 63 | 7.0% | 0.60x | 77.9% |
| 5 | 904 | 58 | 6.4% | 0.55x | 83.4% |
| 6 | 904 | 44 | 4.9% | 0.42x | 87.5% |
| 7 | 905 | 40 | 4.4% | 0.38x | 91.3% |
| 8 | 904 | 47 | 5.2% | 0.44x | 95.7% |
| 9 | 904 | 26 | 2.9% | 0.25x | 98.2% |
| 10 | 904 | 19 | 2.1% | 0.18x | 100.0% |

Calling the top 20% of ranked customers captures 63.3% of all conversions.
RM lead list: `reports/rm_top_1000_leads.csv` (pseudonymised `customer_ref`, age shown as a band).
