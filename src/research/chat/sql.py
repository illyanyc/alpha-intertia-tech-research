"""Conversation database: one store over a small backend interface.

SQLite (aiosqlite) is the default; Postgres (asyncpg) sits behind the same interface. The SQL is
written once with ``?`` placeholders and portable types; the Postgres backend rewrites the
placeholders to ``$n``. JSON-valued columns are stored as text so both engines read them alike.

``CHAT_DB_URL`` picks the backend: unset or ``sqlite:///path`` for SQLite, ``postgresql://...``
for Postgres. A Postgres URL carries a password, so it is read as a secret (see ``config.py``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import aiosqlite
import asyncpg

from research.chat.models import Conversation, ConversationSummary, Message

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_conversations (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, title TEXT NOT NULL, topic TEXT NOT NULL,
    participants TEXT NOT NULL, epoch_id TEXT, status TEXT NOT NULL, stop_reason TEXT, policy TEXT,
    budget_usd DOUBLE PRECISION, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, schema_version INTEGER NOT NULL,
    origin TEXT
);
CREATE INDEX IF NOT EXISTS chat_conversations_epoch ON chat_conversations (epoch_id);
CREATE TABLE IF NOT EXISTS chat_messages (
    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES chat_conversations (id), seq INTEGER NOT NULL,
    parent_id TEXT, sender TEXT NOT NULL, recipients TEXT NOT NULL, kind TEXT NOT NULL, content TEXT NOT NULL,
    payload TEXT, model TEXT, input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,
    cost_usd DOUBLE PRECISION NOT NULL, evidence_ids TEXT NOT NULL, created_at TEXT NOT NULL,
    UNIQUE (conversation_id, seq)
);
CREATE INDEX IF NOT EXISTS chat_messages_conversation ON chat_messages (conversation_id, seq);
CREATE INDEX IF NOT EXISTS chat_messages_parent ON chat_messages (parent_id);
"""

_CONV_COLS = ("id", "kind", "title", "topic", "participants", "epoch_id", "status", "stop_reason", "policy",
              "budget_usd", "created_at", "updated_at", "schema_version", "origin")
# Columns added after the first release, with their types; a database from before gets them on open.
_CONV_MIGRATIONS = {"origin": "TEXT"}
_MSG_COLS = ("id", "conversation_id", "seq", "parent_id", "sender", "recipients", "kind", "content", "payload",
             "model", "input_tokens", "output_tokens", "cost_usd", "evidence_ids", "created_at")


class SqlBackend(Protocol):
    async def executescript(self, script: str) -> None: ...
    async def execute(self, sql: str, args: Sequence[Any] = ()) -> None: ...
    async def fetchall(self, sql: str, args: Sequence[Any] = ()) -> list[dict[str, Any]]: ...
    async def add_column(self, table: str, column: str, kind: str) -> None: ...
    async def close(self) -> None: ...


class SqliteBackend:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._db: aiosqlite.Connection | None = None

    async def open(self) -> SqliteBackend:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self.path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute("PRAGMA foreign_keys = ON")
        return self

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("conversation database is not open")
        return self._db

    async def executescript(self, script: str) -> None:
        await self.db.executescript(script)
        await self.db.commit()

    async def execute(self, sql: str, args: Sequence[Any] = ()) -> None:
        await self.db.execute(sql, tuple(args))
        await self.db.commit()

    async def fetchall(self, sql: str, args: Sequence[Any] = ()) -> list[dict[str, Any]]:
        cur = await self.db.execute(sql, tuple(args))
        return [dict(r) for r in await cur.fetchall()]

    async def add_column(self, table: str, column: str, kind: str) -> None:
        """SQLite has no ADD COLUMN IF NOT EXISTS; a failed ALTER would also pin the connection open."""
        if column not in {r["name"] for r in await self.fetchall(f"PRAGMA table_info({table})")}:
            await self.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None


def to_dollar_placeholders(sql: str) -> str:
    """``?`` -> ``$1, $2, ...``. The store's SQL has no ``?`` inside string literals."""
    parts = sql.split("?")
    return parts[0] + "".join(f"${i}{part}" for i, part in enumerate(parts[1:], start=1))


class PostgresBackend:
    """Takes an asyncpg pool (or anything with ``execute``/``fetch``/``close`` of the same shape)."""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    @classmethod
    async def connect(cls, dsn: str) -> PostgresBackend:
        return cls(await asyncpg.create_pool(dsn, min_size=1, max_size=4))

    async def executescript(self, script: str) -> None:
        await self._pool.execute(script)

    async def execute(self, sql: str, args: Sequence[Any] = ()) -> None:
        await self._pool.execute(to_dollar_placeholders(sql), *args)

    async def fetchall(self, sql: str, args: Sequence[Any] = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in await self._pool.fetch(to_dollar_placeholders(sql), *args)]

    async def add_column(self, table: str, column: str, kind: str) -> None:
        await self._pool.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {kind}")

    async def close(self) -> None:
        await self._pool.close()


def _dump(value: Any) -> str | None:
    return None if value is None else json.dumps(value, sort_keys=True)


def _iso(value: datetime) -> str:
    return value.isoformat()


def _conv_row(c: Conversation) -> tuple[Any, ...]:
    return (c.id, c.kind, c.title, c.topic, _dump(c.participants), c.epoch_id, c.status, c.stop_reason,
            _dump(c.policy), c.budget_usd, _iso(c.created_at), _iso(c.updated_at), c.schema_version,
            _dump(c.origin.model_dump(mode="json")) if c.origin else None)


def _msg_row(m: Message) -> tuple[Any, ...]:
    return (m.id, m.conversation_id, m.seq, m.parent_id, m.sender, _dump(m.recipients), m.kind, m.content,
            _dump(m.payload), m.model, m.input_tokens, m.output_tokens, m.cost_usd, _dump(m.evidence_ids),
            _iso(m.created_at))


def _conv_from(r: dict[str, Any]) -> Conversation:
    return Conversation.model_validate({
        **{k: r[k] for k in _CONV_COLS},
        "participants": json.loads(r["participants"]),
        "policy": json.loads(r["policy"]) if r["policy"] else None,
        "origin": json.loads(r["origin"]) if r.get("origin") else None,
    })


def _msg_from(r: dict[str, Any]) -> Message:
    return Message.model_validate({
        **{k: r[k] for k in _MSG_COLS},
        "recipients": json.loads(r["recipients"]),
        "payload": json.loads(r["payload"]) if r["payload"] else None,
        "evidence_ids": json.loads(r["evidence_ids"]),
    })


def _placeholders(n: int) -> str:
    return ", ".join("?" * n)


class SqlConversationStore:
    """The conversation database interface. The backend decides the engine."""

    def __init__(self, backend: SqlBackend) -> None:
        self.backend = backend

    async def open(self) -> SqlConversationStore:
        await self.backend.executescript(SCHEMA)
        for column, kind in _CONV_MIGRATIONS.items():
            await self.backend.add_column("chat_conversations", column, kind)
        return self

    async def close(self) -> None:
        await self.backend.close()

    async def upsert_conversation(self, c: Conversation) -> None:
        updates = ", ".join(f"{col} = excluded.{col}" for col in _CONV_COLS[1:])
        await self.backend.execute(
            f"INSERT INTO chat_conversations ({', '.join(_CONV_COLS)}) VALUES ({_placeholders(len(_CONV_COLS))}) "  # noqa: S608
            f"ON CONFLICT (id) DO UPDATE SET {updates}",
            _conv_row(c),
        )

    async def next_seq(self, conversation_id: str) -> int:
        rows = await self.backend.fetchall(
            "SELECT COALESCE(MAX(seq), 0) AS top FROM chat_messages WHERE conversation_id = ?", (conversation_id,)
        )
        return int(rows[0]["top"]) + 1

    async def insert_message(self, m: Message) -> bool:
        """Insert unless the id exists. Returns whether a row was written."""
        if await self.get_message(m.id) is not None:
            return False
        await self.backend.execute(
            f"INSERT INTO chat_messages ({', '.join(_MSG_COLS)}) VALUES ({_placeholders(len(_MSG_COLS))})",  # noqa: S608
            _msg_row(m),
        )
        return True

    async def get_conversation(self, conversation_id: str) -> Conversation | None:
        rows = await self.backend.fetchall("SELECT * FROM chat_conversations WHERE id = ?", (conversation_id,))
        return _conv_from(rows[0]) if rows else None

    async def get_message(self, message_id: str) -> Message | None:
        rows = await self.backend.fetchall("SELECT * FROM chat_messages WHERE id = ?", (message_id,))
        return _msg_from(rows[0]) if rows else None

    async def list_conversations(
        self, *, kind: str | None = None, epoch_id: str | None = None, limit: int = 100
    ) -> list[ConversationSummary]:
        where, args = [], []
        if kind:
            where.append("c.kind = ?")
            args.append(kind)
        if epoch_id:
            where.append("c.epoch_id = ?")
            args.append(epoch_id)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        cols = ", ".join(f"c.{col}" for col in _CONV_COLS)
        rows = await self.backend.fetchall(
            f"SELECT {cols}, COUNT(m.id) AS n_messages, COALESCE(SUM(m.input_tokens), 0) AS in_tokens, "  # noqa: S608
            "COALESCE(SUM(m.output_tokens), 0) AS out_tokens, COALESCE(SUM(m.cost_usd), 0) AS cost "
            f"FROM chat_conversations c LEFT JOIN chat_messages m ON m.conversation_id = c.id {clause} "
            f"GROUP BY {cols} ORDER BY c.updated_at DESC LIMIT ?",
            (*args, limit),
        )
        return [
            ConversationSummary(conversation=_conv_from(r), messages=int(r["n_messages"]),
                                input_tokens=int(r["in_tokens"]), output_tokens=int(r["out_tokens"]),
                                cost_usd=round(float(r["cost"]), 6))
            for r in rows
        ]

    async def messages(self, conversation_ids: Sequence[str]) -> list[Message]:
        if not conversation_ids:
            return []
        rows = await self.backend.fetchall(
            f"SELECT * FROM chat_messages WHERE conversation_id IN ({_placeholders(len(conversation_ids))}) "  # noqa: S608
            "ORDER BY created_at, conversation_id, seq",
            tuple(conversation_ids),
        )
        return [_msg_from(r) for r in rows]


async def open_conversation_store(url: str | None, default_path: Path) -> SqlConversationStore:
    """``None`` or ``sqlite:///path`` -> SQLite; ``postgres://`` or ``postgresql://`` -> Postgres."""
    if not url:
        return await SqlConversationStore(await SqliteBackend(default_path).open()).open()
    if url.startswith("sqlite:///"):
        return await SqlConversationStore(await SqliteBackend(Path(url.removeprefix("sqlite:///"))).open()).open()
    if url.startswith(("postgres://", "postgresql://")):
        return await SqlConversationStore(await PostgresBackend.connect(url)).open()
    raise ValueError("CHAT_DB_URL must start with sqlite:/// or postgresql://")
