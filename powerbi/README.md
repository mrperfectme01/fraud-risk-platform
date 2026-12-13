# Power BI dashboard

The dashboard is a **Power BI Project** (`FraudRisk360.pbip`), generated from code by `build_pbip.py`:

```
FraudRisk360.pbip                      ← double-click to open in Power BI Desktop
FraudRisk360.SemanticModel/model.bim   ← 11 tables (Power Query over powerbi/data/*.csv) + 22 DAX measures
FraudRisk360.Report/report.json        ← 4 report pages, 31 visuals
theme/base/CY26SU11.json               ← Power BI base theme the report references
theme/fraud_risk_theme.json            ← colour-blind-safe palette (optional)
measures.dax                           ← the measures, readable
```

## Open it (3 steps)
1. Install **Power BI Desktop** (free) from the Microsoft Store.
2. Double-click `FraudRisk360.pbip`, then click **Home → Refresh** to load about 1M rows from `powerbi/data/`.
3. Optional: **View → Themes → Browse for themes** → `theme/fraud_risk_theme.json`.

Then **File → Save as** gives you a single `.pbix`, if you want one.

**If the data is in a different folder** (for example, on another PC after cloning the repo): **Home → Transform data → Edit parameters → DataFolder**, set the full path to `powerbi\data`, then click Refresh. Running `python powerbi/build_pbip.py` on that machine also resets the path.

## Pages

| Page | Visuals |
|---|---|
| **Fraud Risk Overview** | KPI cards: Fraud Loss, Fraud Value Blocked, Fraud Interception Rate, False Decline Rate, Step-up Friction Rate · daily blocked-vs-lost fraud value · decision-outcome table · transaction-type slicer |
| **Fraud Patterns (SQL)** | fraud count by type · fraud rate by amount band · fraud rate by hour · balance-anomaly table (all from `sql/fraud_profiling.sql`) |
| **Controls & Compliance** | control-effectiveness table with RBI Master Direction mapping · fraud caught per control · legit-traffic friction per control |
| **Customer 360 & Cross-sell** | KPI cards: Leads, Base Conversion Rate, Hot Leads, Hot Lead Conversion Rate, Hot Lead Lift · conversion by decile · gains curve · ranked RM lead table · priority slicer |

## Expected card values (check after Refresh)

| Card | Value |
|---|---|
| Fraud Loss | 399,045 |
| Fraud Value Blocked | 6,323,023,094 (Power BI shows 6.32bn) |
| Fraud Interception Rate | 99.98% |
| False Decline Rate | 0.10% |
| Step-up Friction Rate | 1.68% |
| Leads / Base Conversion Rate | 45,211 / 11.70% |
| Hot Leads / Hot Lead Conversion Rate / Hot Lead Lift | 4,522 / 50.82% / 4.34x |

## Rebuild after a new pipeline run
```powershell
.\.venv\Scripts\python -m frp.pipeline
.\.venv\Scripts\python powerbi\build_pbip.py   # only needed if tables or columns changed
```
Then click **Refresh** in Power BI Desktop. Note that `build_pbip.py` overwrites any manual layout edits you made to the report.
