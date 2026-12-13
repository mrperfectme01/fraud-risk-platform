import sqlite3

import pandas as pd

from frp.audit import AuditTrail
from frp.privacy import mask_for_display, pseudonymise, pseudonymise_series


def test_pseudonymise_is_deterministic_keyed_and_keeps_prefix():
    a = pseudonymise("C1231006815", salt="k1")
    assert a == pseudonymise("C1231006815", salt="k1")
    assert a != pseudonymise("C1231006815", salt="k2")
    assert a.startswith("C") and "1231006815" not in a
    assert pseudonymise("M1979787155", salt="k1").startswith("M")


def test_series_matches_scalar():
    s = pd.Series(["C1", "M2", "C1"])
    out = pseudonymise_series(s, salt="k")
    assert list(out) == [pseudonymise(v, salt="k") for v in s]


def test_display_mask():
    assert mask_for_display("C1231006815") == "C12*****815"


def test_audit_chain_verifies_and_detects_tampering(tmp_path):
    trail = AuditTrail(tmp_path / "a.db")
    for i in range(5):
        trail.append("payment_decision", {"i": i, "decision": "allow"})
    assert trail.verify()["valid"]

    con = sqlite3.connect(tmp_path / "a.db")
    try:                                  # triggers block in-place edits...
        con.execute("UPDATE audit_log SET payload='{}' WHERE seq=3")
        raise AssertionError("update should be rejected")
    except sqlite3.DatabaseError:
        pass
    con.execute("DROP TRIGGER audit_no_update")   # ...an attacker with file access drops them
    con.execute("""UPDATE audit_log SET payload='{"decision":"block","i":2}' WHERE seq=3""")
    con.commit()
    con.close()
    res = trail.verify()
    assert not res["valid"] and res["broken_at_seq"] == 3


def test_anchor_detects_rebuilt_chain(tmp_path):
    trail = AuditTrail(tmp_path / "a.db")
    trail.append("e", {"x": 1})
    trail.append("e", {"x": 2})
    trail.anchor()
    con = sqlite3.connect(tmp_path / "a.db")
    con.execute("DROP TRIGGER audit_no_delete")
    con.execute("DELETE FROM audit_log")
    con.commit()
    con.close()
    trail.append("e", {"x": 99})      # forged, internally consistent new chain
    trail.append("e", {"x": 100})
    res = trail.verify()
    assert not res["valid"] and "anchor" in res["reason"]
