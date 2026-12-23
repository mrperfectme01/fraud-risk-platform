import threading

import numpy as np
import pandas as pd
import pytest

from frp.audit import AuditTrail
from frp.features import ALL_FEATURES, FEATURES, build_feature_row, build_features

EDGE_CASES = [  # zero balances, exact drain, near-drain, merchant, cap amount, zero amount, hour wrap
    {"step": 1, "type": "TRANSFER", "amount": 181.0, "oldbalanceOrg": 181.0, "oldbalanceDest": 0.0, "nameDest": "C1"},
    {"step": 24, "type": "CASH_OUT", "amount": 181.0, "oldbalanceOrg": 181.005, "oldbalanceDest": 5.0, "nameDest": "C2"},
    {"step": 743, "type": "PAYMENT", "amount": 9.5, "oldbalanceOrg": 0.0, "oldbalanceDest": 0.0, "nameDest": "M3"},
    {"step": 400, "type": "TRANSFER", "amount": 10_000_000.0, "oldbalanceOrg": 2e7, "oldbalanceDest": 1.0, "nameDest": "C4"},
    {"step": 23, "type": "CASH_IN", "amount": 0.0, "oldbalanceOrg": 50.0, "oldbalanceDest": 0.0, "nameDest": "C5",
     "newbalanceOrig": 50.0, "newbalanceDest": 0.0},
    {"step": 600, "type": "DEBIT", "amount": 1e-3, "oldbalanceOrg": 1e-3, "oldbalanceDest": 1e9, "nameDest": "C6"},
]


@pytest.mark.parametrize("features", [FEATURES, ALL_FEATURES])
def test_single_row_features_match_batch_features_exactly(synthetic_df, features):
    rows = pd.concat([synthetic_df.sample(3_000, random_state=11), pd.DataFrame(EDGE_CASES)], ignore_index=True)
    rows[["newbalanceOrig", "newbalanceDest"]] = rows[["newbalanceOrig", "newbalanceDest"]].fillna(0.0)
    batch = build_features(rows, features).to_numpy(float)
    single = np.vstack([build_feature_row(r, features).to_numpy() for r in rows.to_dict("records")])
    np.testing.assert_array_equal(single, batch)


def test_api_path_without_post_payment_balances_matches_batch(synthetic_df):
    """The API never receives post-payment balances; the batch path then treats them as zero too."""
    rows = synthetic_df.sample(500, random_state=12).drop(columns=["newbalanceOrig", "newbalanceDest"])
    batch = build_features(rows, FEATURES).to_numpy(float)
    single = np.vstack([build_feature_row(r, FEATURES).to_numpy() for r in rows.to_dict("records")])
    np.testing.assert_array_equal(single, batch)


def test_reused_audit_connection_keeps_the_chain_valid_under_concurrency(tmp_path):
    trail = AuditTrail(tmp_path / "a.db")
    threads = [threading.Thread(target=lambda i=i: [trail.append("t", {"thread": i, "n": n}) for n in range(50)])
               for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    other = AuditTrail(tmp_path / "a.db")            # a second writer (e.g. another process) continues the chain
    other.append("t", {"from": "second writer"})
    trail.append("t", {"from": "first writer again"})
    v = AuditTrail(tmp_path / "a.db").verify()
    assert v["valid"] and v["entries"] == 8 * 50 + 2
    trail.close()
    other.close()
    trail.append("t", {"after": "close"})              # reopens on demand
    assert AuditTrail(tmp_path / "a.db").verify()["entries"] == 8 * 50 + 3
