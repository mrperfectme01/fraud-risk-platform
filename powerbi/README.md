# Power BI dashboard: build guide

The pipeline writes every table the dashboard needs to `powerbi/data/`. A `.pbix` file is binary
and can't be generated from code, so you build the report once in Power BI Desktop (about 20
minutes) and click **Refresh** after each pipeline run.

## 1. Load data
Power BI Desktop → **Get data → Text/CSV** → load each file in `powerbi/data/`:

| Table | Grain | Used for |
|---|---|---|
| `fact_fraud_decisions` | one row per test-period transaction | fraud KPIs, decision mix, outcomes |
| `fraud_kpi_daily` | one row per simulated day | trend lines |
| `control_effectiveness` | one row per control | RBI control performance |
| `profile_*` | SQL profiling outputs | fraud-pattern page |
| `fact_leads` | one row per customer (ranked) | RM lead list |
| `campaign_lift` | one row per decile | gains / lift chart |
| `model_metrics` | key-value | KPI cards for model quality |

No relationships are required: each page uses one fact table. Optionally relate
`fraud_kpi_daily[day]` 1→* `fact_fraud_decisions[day]`.

## 2. Measures
Create a blank table named `_Measures` (Enter data → OK), then add each measure from
`measures.dax` (Modeling → New measure, paste one at a time).

Formats: rates as percentage (2 dp), values as whole number with thousands separator.

## 3. Pages

**Page 1: Fraud Risk Overview**
* Cards: Fraud Loss, Fraud Prevented (Blocked), Fraud Interception Rate, False Decline Rate, Step-up Friction Rate
* Line chart: `fraud_kpi_daily[day]` vs fraud_loss, fraud_prevented
* Stacked bar: `fact_fraud_decisions[type]` by `outcome`
* Slicers: type, decision

**Page 2: Fraud Patterns (SQL)**
* Clustered bar: `profile_fraud_by_type` (fraud_rate_pct by type)
* Column: `profile_fraud_by_amount_band` (fraud_count by amount_band)
* Table: `profile_balance_anomalies`
* Line: `profile_fraud_by_hour_of_day`

**Page 3: Controls & Compliance**
* Table: `control_effectiveness` (control_id, control, action, rbi_area, hits, fraud_hits, precision, fraud_recall)
* Bar: legit_hit_rate by control (the customer-friction cost of each control)

**Page 4: Customer 360 / Cross-sell**
* Cards: Leads, Conversion Rate, Lift vs Base (filtered to priority = Hot)
* Combo chart: `campaign_lift[decile]`: conversion_rate (columns), cum_conversions_captured_pct (line)
* Table: top leads from `fact_leads` sorted by rank (customer_ref, age_band, job, propensity, priority, suggested_channel)
* Slicers: priority, job, age_band

## 4. Refresh
After `python -m frp.pipeline`, open the `.pbix` and click **Home → Refresh**.
