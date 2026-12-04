"""Human review of an AI draft: the record shows who decided, when, and what changed.

- Local users with salted PBKDF2 password hashes (logs/users.json, never committed).
- Signing re-asks for the password (21 CFR 11.200(a): two components at each signing when
  signings are not continuous) and records the meaning of the signature (11.50).
- The AI draft is kept unchanged next to the reviewer's final text, with a diff
  (SOP-QA-001 6.8.3; SOP-QA-040 6.4). AI origin stays visible in the final record.

Limit: this is a demonstration of the record structure, not a validated e-signature
system (no PKI, no SSO, single machine).
"""

from __future__ import annotations

import difflib
import hashlib
import hmac
import json
import os
from datetime import datetime, timezone

from app import config

USERS_PATH = config.LOG_DIR / "users.json"
ROLES = ("investigator", "qa_reviewer")
MEANINGS = {
    "accept": "Reviewed: AI draft accepted as the investigator's draft",
    "edit": "Reviewed: AI draft edited and accepted as the investigator's draft",
    "reject": "Reviewed: AI draft rejected",
}
_ITERATIONS = 200_000


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _ITERATIONS).hex()


def _load() -> dict:
    return json.loads(USERS_PATH.read_text()) if USERS_PATH.exists() else {}


def create_user(username: str, full_name: str, role: str, password: str) -> None:
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    if len(password) < 8:
        raise ValueError("password must have at least 8 characters")
    users = _load()
    if username in users:
        raise ValueError(f"user {username} exists")
    salt = os.urandom(16)
    users[username] = {"full_name": full_name, "role": role, "salt": salt.hex(), "hash": _hash(password, salt),
                       "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    USERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    USERS_PATH.write_text(json.dumps(users, indent=2))


def authenticate(username: str, password: str) -> dict | None:
    u = _load().get(username)
    if not u:
        return None
    ok = hmac.compare_digest(_hash(password, bytes.fromhex(u["salt"])), u["hash"])
    return {"username": username, "full_name": u["full_name"], "role": u["role"]} if ok else None


def sign_review(audit_log, *, username: str, password: str, case_id: str, draft_audit: dict,
                decision: str, ai_text: str, final_text: str, comment: str = "") -> dict:
    """Append the signed review to the audit trail. Raises PermissionError on a bad password."""
    user = authenticate(username, password)
    if user is None:
        audit_log.append(username or "unknown", "signature_failed", {"case_id": case_id})
        raise PermissionError("user name or password is wrong")
    if decision not in MEANINGS:
        raise ValueError(f"decision must be one of {list(MEANINGS)}")
    if decision == "accept" and final_text.strip() != ai_text.strip():
        decision = "edit"  # the record must say the text was changed
    diff = "\n".join(difflib.unified_diff(ai_text.splitlines(), final_text.splitlines(),
                                          "ai_draft", "final", lineterm=""))
    return audit_log.append(user["username"], "review_signed", {
        "case_id": case_id,
        "signer": user,
        "meaning": MEANINGS[decision],
        "decision": decision,
        "signed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "draft_audit_seq": draft_audit.get("seq"),
        "draft_audit_hash": draft_audit.get("hash"),
        "ai_text_sha256": hashlib.sha256(ai_text.encode()).hexdigest(),
        "final_text_sha256": hashlib.sha256(final_text.encode()).hexdigest(),
        "ai_text": ai_text,
        "final_text": final_text,
        "diff": diff,
        "comment": comment,
        "note": "AI-assisted draft (SOP-QA-001 6.8). Classification, approval and closure remain QA decisions.",
    })
