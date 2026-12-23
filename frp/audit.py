"""Tamper-evident, append-only decision audit trail.

Each entry stores prev_hash and hash = SHA-256(seq | ts | event_type | canonical_payload | prev_hash).
Changing, deleting or reordering any entry breaks every hash after it, which verify() detects.
SQLite triggers additionally reject UPDATE/DELETE. Because someone with raw file access could
drop the triggers and rebuild the whole chain, the head hash is periodically "anchored" to a
separate file (or, in production, a WORM store / SIEM), and verify() checks those anchors too.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

GENESIS_HASH = "0" * 64

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
    seq        INTEGER PRIMARY KEY,
    ts_utc     TEXT    NOT NULL,
    event_type TEXT    NOT NULL,
    payload    TEXT    NOT NULL,
    prev_hash  TEXT    NOT NULL,
    hash       TEXT    NOT NULL UNIQUE
);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
"""


def canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def compute_hash(seq: int, ts: str, event_type: str, payload: str, prev_hash: str) -> str:
    return hashlib.sha256(f"{seq}|{ts}|{event_type}|{payload}|{prev_hash}".encode()).hexdigest()


class AuditTrail:
    def __init__(self, path: str | Path, anchors_path: str | Path | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.anchors_path = Path(anchors_path) if anchors_path else self.path.with_suffix(".anchors.jsonl")
        self._lock = threading.Lock()
        self._writer: sqlite3.Connection | None = None   # one write connection, reused by append()
        con = self._connect()
        try:
            con.executescript(_SCHEMA)
        finally:
            con.close()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        con.execute("PRAGMA journal_mode=WAL")
        return con

    def _write_connection(self) -> sqlite3.Connection:
        """Opened once and kept: connecting per append costs more than the insert itself. Writes are
        serialised by self._lock (threads) and BEGIN IMMEDIATE (other processes)."""
        if self._writer is None:
            self._writer = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            self._writer.execute("PRAGMA journal_mode=WAL")
        return self._writer

    def close(self) -> None:
        with self._lock:
            if self._writer is not None:
                self._writer.close()
                self._writer = None

    def append(self, event_type: str, payload: dict) -> dict:
        body = canonical(payload)
        with self._lock:
            con = self._write_connection()
            try:
                con.execute("BEGIN IMMEDIATE")
                row = con.execute("SELECT seq, hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
                seq, prev = (row[0] + 1, row[1]) if row else (1, GENESIS_HASH)
                ts = datetime.now(timezone.utc).isoformat(timespec="microseconds")
                h = compute_hash(seq, ts, event_type, body, prev)
                con.execute("INSERT INTO audit_log VALUES (?,?,?,?,?,?)", (seq, ts, event_type, body, prev, h))
                con.execute("COMMIT")
            except Exception:
                if con.in_transaction:
                    con.execute("ROLLBACK")
                raise
        return {"seq": seq, "hash": h, "prev_hash": prev, "ts_utc": ts}

    def head(self) -> dict:
        con = self._connect()
        try:
            row = con.execute("SELECT seq, hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
        finally:
            con.close()
        return {"seq": row[0], "hash": row[1]} if row else {"seq": 0, "hash": GENESIS_HASH}

    def anchor(self) -> dict:
        """Publish the current head hash outside the database."""
        h = self.head() | {"anchored_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with self.anchors_path.open("a") as f:
            f.write(json.dumps(h) + "\n")
        return h

    def verify(self) -> dict:
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT seq, ts_utc, event_type, payload, prev_hash, hash FROM audit_log ORDER BY seq").fetchall()
        finally:
            con.close()
        prev, expected_seq = GENESIS_HASH, 1
        by_seq = {}
        for seq, ts, et, payload, prev_hash, h in rows:
            problem = None
            if seq != expected_seq:
                problem = f"sequence gap: expected {expected_seq}, found {seq}"
            elif prev_hash != prev:
                problem = "prev_hash does not match previous entry"
            elif compute_hash(seq, ts, et, payload, prev_hash) != h:
                problem = "entry content does not match its hash"
            if problem:
                return {"valid": False, "entries": len(rows), "broken_at_seq": seq, "reason": problem}
            by_seq[seq] = h
            prev, expected_seq = h, seq + 1
        if self.anchors_path.exists():
            for line in self.anchors_path.read_text().splitlines():
                a = json.loads(line)
                if a["seq"] and by_seq.get(a["seq"]) != a["hash"]:
                    return {"valid": False, "entries": len(rows), "broken_at_seq": a["seq"],
                            "reason": "chain does not match an external anchor (chain was rebuilt)"}
        return {"valid": True, "entries": len(rows), "head_hash": prev, "broken_at_seq": None}
