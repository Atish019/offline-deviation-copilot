"""Append-only, hash-chained audit trail in SQLite (21 CFR 11.10(e), Annex 11 section 9).

Each entry stores the SHA-256 of the previous entry, so changing or removing any past
entry breaks the chain from that point on, and verify() reports where. SQLite triggers
refuse UPDATE and DELETE through normal access.

Limit, stated plainly: someone with write access to the file could rebuild the whole
chain. A production system anchors the latest hash outside the file (a signed report,
a WORM store); here the evaluation report prints the head hash for that purpose.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
    seq       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        TEXT NOT NULL,
    actor     TEXT NOT NULL,
    action    TEXT NOT NULL,
    payload   TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash      TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
"""


def _entry_hash(seq: int, ts: str, actor: str, action: str, payload: str, prev_hash: str) -> str:
    body = json.dumps(
        {"seq": seq, "ts": ts, "actor": actor, "action": action, "payload": payload, "prev": prev_hash},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, isolation_level=None)

    def append(self, actor: str, action: str, payload: dict) -> dict:
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        body = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")  # read head + insert atomically
            row = con.execute("SELECT seq, hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
            seq, prev = (row[0] + 1, row[1]) if row else (1, GENESIS)
            h = _entry_hash(seq, ts, actor, action, body, prev)
            con.execute(
                "INSERT INTO audit_log (seq, ts, actor, action, payload, prev_hash, hash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (seq, ts, actor, action, body, prev, h),
            )
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        finally:
            con.close()
        return {"seq": seq, "ts": ts, "hash": h}

    def verify(self) -> tuple[bool, int | None]:
        """Return (True, None) if the chain is intact, else (False, first bad seq)."""
        prev = GENESIS
        expected_seq = 1
        with self._connect() as con:
            rows = con.execute(
                "SELECT seq, ts, actor, action, payload, prev_hash, hash FROM audit_log ORDER BY seq"
            ).fetchall()
        for seq, ts, actor, action, payload, prev_hash, h in rows:
            if seq != expected_seq or prev_hash != prev:
                return False, seq
            if _entry_hash(seq, ts, actor, action, payload, prev_hash) != h:
                return False, seq
            prev, expected_seq = h, seq + 1
        return True, None

    def head(self) -> str:
        with self._connect() as con:
            row = con.execute("SELECT hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
        return row[0] if row else GENESIS

    def entries(self, limit: int = 50) -> list[dict]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT seq, ts, actor, action, payload, hash FROM audit_log ORDER BY seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"seq": s, "ts": t, "actor": a, "action": ac, "payload": json.loads(p), "hash": h}
            for s, t, a, ac, p, h in rows
        ]
