import pytest

from app import review
from app.audit import AuditLog


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "USERS_PATH", tmp_path / "users.json")
    review.create_user("qa1", "Asha Rao", "qa_reviewer", "correct-horse")
    return AuditLog(tmp_path / "audit.db")


def test_wrong_password_is_refused_and_logged(setup):
    with pytest.raises(PermissionError):
        review.sign_review(setup, username="qa1", password="nope", case_id="NEW-001",
                           draft_audit={"seq": 1, "hash": "x"}, decision="accept", ai_text="a", final_text="a")
    assert setup.entries()[0]["action"] == "signature_failed"


def test_signed_review_keeps_draft_final_and_diff(setup):
    entry = review.sign_review(setup, username="qa1", password="correct-horse", case_id="NEW-001",
                               draft_audit={"seq": 7, "hash": "abc"}, decision="accept",
                               ai_text="line one\nline two", final_text="line one\nline 2")
    payload = setup.entries()[0]["payload"]
    assert payload["decision"] == "edit"  # text changed, so "accept as drafted" is not recorded
    assert payload["meaning"].startswith("Reviewed")
    assert payload["ai_text"] == "line one\nline two" and payload["final_text"] == "line one\nline 2"
    assert "-line two" in payload["diff"] and "+line 2" in payload["diff"]
    assert payload["signer"]["full_name"] == "Asha Rao" and entry["seq"] == 1
    assert setup.verify() == (True, None)


def test_passwords_are_not_stored_in_clear(setup):
    assert "correct-horse" not in review.USERS_PATH.read_text()
