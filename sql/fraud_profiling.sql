-- Fraud pattern profiling on the pseudonymised PaySim table `transactions` (SQLite).
-- Each query is introduced by a "-- name:" line; frp/sql_profile.py runs them in order and
-- writes each result to reports/sql/<name>.csv and powerbi/data/profile_<name>.csv.

-- name: dataset_overview
SELECT COUNT(*)                                   AS txn_count,
       SUM(isFraud)                               AS fraud_count,
       ROUND(100.0 * SUM(isFraud) / COUNT(*), 4)  AS fraud_rate_pct,
       ROUND(SUM(amount), 2)                      AS total_amount,
       ROUND(SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END), 2) AS fraud_amount,
       MIN(step) AS first_step, MAX(step) AS last_step
FROM transactions;

-- name: fraud_by_type
SELECT type,
       COUNT(*)                                   AS txn_count,
       SUM(isFraud)                               AS fraud_count,
       ROUND(100.0 * SUM(isFraud) / COUNT(*), 4)  AS fraud_rate_pct,
       ROUND(SUM(amount), 2)                      AS total_amount,
       ROUND(SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END), 2) AS fraud_amount,
       ROUND(AVG(CASE WHEN isFraud = 1 THEN amount END), 2)        AS avg_fraud_amount,
       ROUND(AVG(CASE WHEN isFraud = 0 THEN amount END), 2)        AS avg_legit_amount
FROM transactions
GROUP BY type
ORDER BY fraud_count DESC, txn_count DESC;

-- name: fraud_by_amount_band
SELECT CASE WHEN amount <      10000 THEN '1. < 10K'
            WHEN amount <     100000 THEN '2. 10K - 100K'
            WHEN amount <    1000000 THEN '3. 100K - 1M'
            WHEN amount <   10000000 THEN '4. 1M - 10M'
            ELSE                          '5. >= 10M' END AS amount_band,
       COUNT(*)                                   AS txn_count,
       SUM(isFraud)                               AS fraud_count,
       ROUND(100.0 * SUM(isFraud) / COUNT(*), 4)  AS fraud_rate_pct,
       ROUND(SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END), 2) AS fraud_amount
FROM transactions
WHERE type IN ('TRANSFER', 'CASH_OUT')
GROUP BY amount_band
ORDER BY amount_band;

-- name: balance_anomalies
-- Balance-arithmetic anomalies on the two fraud-bearing types.
WITH flags AS (
  SELECT isFraud,
         CASE WHEN oldbalanceOrg > 0 AND ABS(amount - oldbalanceOrg) < 0.01 THEN 1 ELSE 0 END AS orig_fully_drained,
         CASE WHEN ABS(oldbalanceOrg - amount - newbalanceOrig) > 0.01        THEN 1 ELSE 0 END AS orig_balance_mismatch,
         CASE WHEN oldbalanceOrg = 0 AND newbalanceOrig = 0                    THEN 1 ELSE 0 END AS orig_zero_balance,
         CASE WHEN oldbalanceDest = 0 AND newbalanceDest = 0 AND amount > 0    THEN 1 ELSE 0 END AS dest_balance_not_updated,
         CASE WHEN ABS(oldbalanceDest + amount - newbalanceDest) > 0.01        THEN 1 ELSE 0 END AS dest_balance_mismatch
  FROM transactions
  WHERE type IN ('TRANSFER', 'CASH_OUT')
)
SELECT 'orig_fully_drained' AS anomaly, SUM(orig_fully_drained) AS txns_flagged,
       SUM(orig_fully_drained * isFraud) AS frauds_flagged,
       ROUND(100.0 * SUM(orig_fully_drained * isFraud) / NULLIF(SUM(orig_fully_drained), 0), 3) AS fraud_rate_when_flagged_pct,
       ROUND(100.0 * SUM(orig_fully_drained * isFraud) / NULLIF(SUM(isFraud), 0), 2)            AS share_of_all_fraud_pct
FROM flags
UNION ALL
SELECT 'orig_balance_mismatch', SUM(orig_balance_mismatch), SUM(orig_balance_mismatch * isFraud),
       ROUND(100.0 * SUM(orig_balance_mismatch * isFraud) / NULLIF(SUM(orig_balance_mismatch), 0), 3),
       ROUND(100.0 * SUM(orig_balance_mismatch * isFraud) / NULLIF(SUM(isFraud), 0), 2)
FROM flags
UNION ALL
SELECT 'orig_zero_balance', SUM(orig_zero_balance), SUM(orig_zero_balance * isFraud),
       ROUND(100.0 * SUM(orig_zero_balance * isFraud) / NULLIF(SUM(orig_zero_balance), 0), 3),
       ROUND(100.0 * SUM(orig_zero_balance * isFraud) / NULLIF(SUM(isFraud), 0), 2)
FROM flags
UNION ALL
SELECT 'dest_balance_not_updated', SUM(dest_balance_not_updated), SUM(dest_balance_not_updated * isFraud),
       ROUND(100.0 * SUM(dest_balance_not_updated * isFraud) / NULLIF(SUM(dest_balance_not_updated), 0), 3),
       ROUND(100.0 * SUM(dest_balance_not_updated * isFraud) / NULLIF(SUM(isFraud), 0), 2)
FROM flags
UNION ALL
SELECT 'dest_balance_mismatch', SUM(dest_balance_mismatch), SUM(dest_balance_mismatch * isFraud),
       ROUND(100.0 * SUM(dest_balance_mismatch * isFraud) / NULLIF(SUM(dest_balance_mismatch), 0), 3),
       ROUND(100.0 * SUM(dest_balance_mismatch * isFraud) / NULLIF(SUM(isFraud), 0), 2)
FROM flags;

-- name: fraud_by_hour_of_day
-- PaySim step = 1 simulated hour.
SELECT step % 24                                  AS hour_of_day,
       COUNT(*)                                   AS txn_count,
       SUM(isFraud)                               AS fraud_count,
       ROUND(100.0 * SUM(isFraud) / COUNT(*), 4)  AS fraud_rate_pct
FROM transactions
GROUP BY hour_of_day
ORDER BY hour_of_day;

-- name: legacy_flag_effectiveness
-- How the dataset's built-in rule (isFlaggedFraud) performs against actual fraud.
SELECT isFlaggedFraud, isFraud, COUNT(*) AS txn_count, ROUND(SUM(amount), 2) AS amount
FROM transactions
GROUP BY isFlaggedFraud, isFraud
ORDER BY isFlaggedFraud, isFraud;

-- name: transfer_then_cashout_chains
-- Fraud TRANSFERs followed by a fraud CASH_OUT of the same amount in the same hour (mule cash-out).
SELECT COUNT(DISTINCT t.rowid)                           AS fraud_transfers,
       COUNT(DISTINCT CASE WHEN c.rowid IS NOT NULL THEN t.rowid END) AS transfers_with_matching_cashout,
       ROUND(100.0 * COUNT(DISTINCT CASE WHEN c.rowid IS NOT NULL THEN t.rowid END)
             / NULLIF(COUNT(DISTINCT t.rowid), 0), 2)    AS chained_pct
FROM transactions t
LEFT JOIN transactions c
       ON c.isFraud = 1 AND c.type = 'CASH_OUT' AND c.step = t.step AND ABS(c.amount - t.amount) < 0.01
WHERE t.isFraud = 1 AND t.type = 'TRANSFER';

-- name: repeat_fraud_destinations
-- Pseudonymised destination accounts receiving more than one fraudulent transfer (mule candidates).
SELECT nameDest AS dest_ref,
       COUNT(*) AS fraud_receipts,
       ROUND(SUM(amount), 2) AS fraud_amount_received,
       MIN(step) AS first_seen_step, MAX(step) AS last_seen_step
FROM transactions
WHERE isFraud = 1 AND type = 'TRANSFER'
GROUP BY nameDest
HAVING COUNT(*) > 1
ORDER BY fraud_receipts DESC, fraud_amount_received DESC
LIMIT 50;
