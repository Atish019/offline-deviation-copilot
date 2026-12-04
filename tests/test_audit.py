import sqlite3

import pytest

from app.audit import GENESIS, AuditLog


def test_chain_is_intact_after_appends(tmp_path):
    log = AuditLog(tmp_path / "a.db")
    assert log.head() == GENESIS
    first = log.append("u1", "sop_qa", {"q": "one"})
    second = log.append("u1", "sop_qa", {"q": "two"})
    assert (first["seq"], second["seq"]) == (1, 2)
    assert log.verify() == (True, None)
    assert log.head() == second["hash"]


def test_update_and_delete_are_refused(tmp_path):
    log = AuditLog(tmp_path / "a.db")
    log.append("u1", "sop_qa", {"q": "one"})
    con = sqlite3.connect(tmp_path / "a.db")
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("UPDATE audit_log SET payload = '{}' WHERE seq = 1")
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("DELETE FROM audit_log WHERE seq = 1")


def test_tampering_is_detected(tmp_path):
    log = AuditLog(tmp_path / "a.db")
    for i in range(3):
        log.append("u1", "sop_qa", {"q": i})
    con = sqlite3.connect(tmp_path / "a.db")
    con.execute("DROP TRIGGER audit_no_update")  # an attacker with file access
    con.execute("""UPDATE audit_log SET payload = '{"q": 99}' WHERE seq = 2""")
    con.commit()
    assert log.verify() == (False, 2)
