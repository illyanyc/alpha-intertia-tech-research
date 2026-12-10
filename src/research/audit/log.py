"""The append-only event log: SQLite with UPDATE and DELETE refused by triggers, plus a JSONL copy.

Only the writer service opens the database read-write; it runs as the ``research-audit`` user, which
owns the directory (mode 700), so agent processes cannot open it at all. The JSONL copy gets the
filesystem append-only attribute (``chattr +a``) at install, so not even the audit user can rewrite it.

Records are conversation headers and messages from ``research.chat``. A message id is immutable: the
same id with the same content is a duplicate and is skipped; the same id with different content is
appended as a ``message_conflict`` (the original stays, and the attempt is on the record). A
conversation header that changes (status, stop reason) is appended as a new version.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from research.audit.chain import GENESIS, Checkpoint, Event, Report, Signer, digest, event_hash, utcnow, verify

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY, ts TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL, conversation_id TEXT,
    digest TEXT NOT NULL, body TEXT NOT NULL, peer_uid INTEGER, prev_hash TEXT NOT NULL, hash TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS events_key ON events (key, digest);
CREATE TABLE IF NOT EXISTS checkpoints (
    id INTEGER PRIMARY KEY, seq INTEGER NOT NULL, head_hash TEXT NOT NULL, ts TEXT NOT NULL,
    prev_signature TEXT NOT NULL, public_key TEXT NOT NULL, signature TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS checkpoints_no_update BEFORE UPDATE ON checkpoints
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS checkpoints_no_delete BEFORE DELETE ON checkpoints
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
"""

RECORDS = ("conversation", "message")
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,159}$")
MAX_BODY_BYTES = 2_000_000
_COLS = ("seq", "ts", "kind", "key", "conversation_id", "digest", "body", "peer_uid", "prev_hash", "hash")


class RecordRejected(ValueError):
    pass


@dataclass(frozen=True)
class AppendResult:
    status: str  # appended | duplicate | conflict
    seq: int | None
    key: str

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "seq": self.seq, "key": self.key}


def _check(record: str, data: Any) -> tuple[str, str]:
    """-> (key, conversation_id). Only the fields the log relies on are checked; the rest is kept as sent."""
    if record not in RECORDS:
        raise RecordRejected(f"unknown record {record!r}")
    if not isinstance(data, dict):
        raise RecordRejected("data must be an object")
    rid = data.get("id")
    if not isinstance(rid, str) or not ID_PATTERN.match(rid):
        raise RecordRejected("id is missing or malformed")
    if record == "conversation":
        if data.get("kind") not in ("room", "handoff"):
            raise RecordRejected("conversation kind must be room or handoff")
        return f"conversation:{rid}", rid
    cid = data.get("conversation_id")
    if not isinstance(cid, str) or not ID_PATTERN.match(cid):
        raise RecordRejected("conversation_id is missing or malformed")
    if not isinstance(data.get("sender"), str) or not data["sender"]:
        raise RecordRejected("sender is missing")
    return f"message:{rid}", cid


def _row_event(r: sqlite3.Row | tuple[Any, ...]) -> Event:
    d = dict(zip(_COLS, tuple(r), strict=True))
    d["body"] = json.loads(d["body"])
    return Event(**d)


class AuditLog:
    def __init__(self, path: Path, *, mirror_path: Path | None = None, readonly: bool = False) -> None:
        self.path = path
        self.mirror_path = mirror_path
        self.readonly = readonly
        if readonly:
            self.db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def head(self) -> tuple[int, str]:
        row = self.db.execute("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        return (row[0], row[1]) if row else (0, GENESIS)

    def append(self, record: str, data: dict[str, Any], peer_uid: int | None = None) -> AppendResult:
        if self.readonly:
            raise RuntimeError("read-only audit log")
        key, conversation_id = _check(record, data)
        body_digest = digest(data)
        if len(json.dumps(data)) > MAX_BODY_BYTES:
            raise RecordRejected("record is too large")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            if self.db.execute("SELECT 1 FROM events WHERE key = ? AND digest = ?", (key, body_digest)).fetchone():
                self.db.execute("COMMIT")
                return AppendResult("duplicate", None, key)
            prior = self.db.execute("SELECT 1 FROM events WHERE key = ? LIMIT 1", (key,)).fetchone()
            kind = "message_conflict" if (record == "message" and prior) else record
            seq, prev = self.head()
            unhashed = {"seq": seq + 1, "ts": utcnow(), "kind": kind, "key": key, "conversation_id": conversation_id,
                        "digest": body_digest, "body": data, "peer_uid": peer_uid, "prev_hash": prev}
            ev = Event(**unhashed, hash=event_hash(unhashed))
            self.db.execute(f"INSERT INTO events ({', '.join(_COLS)}) VALUES ({', '.join('?' * len(_COLS))})",  # noqa: S608
                            (ev.seq, ev.ts, ev.kind, ev.key, ev.conversation_id, ev.digest,
                             json.dumps(ev.body, sort_keys=True), ev.peer_uid, ev.prev_hash, ev.hash))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self._mirror(ev)
        return AppendResult("conflict" if kind == "message_conflict" else "appended", ev.seq, key)

    def _mirror(self, ev: Event) -> None:
        if self.mirror_path is None:
            return
        with self.mirror_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ev.to_dict(), sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def events(self, after: int = 0, limit: int | None = None, upto: int | None = None) -> Iterator[Event]:
        sql, args = "SELECT * FROM events WHERE seq > ?", [after]
        if upto is not None:
            sql += " AND seq <= ?"
            args.append(upto)
        sql += " ORDER BY seq"
        if limit is not None:
            sql += " LIMIT ?"
            args.append(limit)
        for r in self.db.execute(sql, args):
            yield _row_event(r)

    def event(self, seq: int) -> Event | None:
        row = self.db.execute("SELECT * FROM events WHERE seq = ?", (seq,)).fetchone()
        return _row_event(row) if row else None

    def checkpoints(self) -> list[Checkpoint]:
        rows = self.db.execute("SELECT id, seq, head_hash, ts, prev_signature, public_key, signature "
                               "FROM checkpoints ORDER BY id").fetchall()
        return [Checkpoint(*r) for r in rows]

    def checkpoint(self, signer: Signer, *, force: bool = False) -> Checkpoint | None:
        """Sign the current head. Skipped when the head has not moved since the last checkpoint."""
        seq, head = self.head()
        cps = self.checkpoints()
        last = cps[-1] if cps else None
        if seq == 0 or (last is not None and last.seq == seq and not force):
            return None
        unsigned = Checkpoint(id=(last.id + 1) if last else 1, seq=seq, head_hash=head, ts=utcnow(),
                              prev_signature=last.signature if last else "", public_key=signer.public_key,
                              signature="")
        cp = Checkpoint(**{**unsigned.to_dict(), "signature": signer.sign(unsigned)})
        self.db.execute("INSERT INTO checkpoints (id, seq, head_hash, ts, prev_signature, public_key, signature) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (cp.id, cp.seq, cp.head_hash, cp.ts, cp.prev_signature, cp.public_key, cp.signature))
        return cp

    def mirror_hashes(self) -> list[str] | None:
        if self.mirror_path is None or not self.mirror_path.exists():
            return None
        with self.mirror_path.open(encoding="utf-8") as fh:
            return [json.loads(line)["hash"] for line in fh if line.strip()]

    def verify(self, pinned_key: str | None = None) -> Report:
        return verify(self.events(), self.checkpoints(), pinned_key=pinned_key, mirror_hashes=self.mirror_hashes())
