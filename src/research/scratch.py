"""Per-epoch scratch memory: one SQLite file holding the working stages, tool traces, and the
current notebook path. It is exported into the epoch record at the end, then deleted.
It is not a second search index.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite
from pydantic import BaseModel

_SCHEMA = """
CREATE TABLE IF NOT EXISTS stages (name TEXT PRIMARY KEY, json TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS traces (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, role TEXT NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Scratch:
    def __init__(self, root: Path, epoch_id: str) -> None:
        self.path = root / f"{epoch_id}.sqlite"
        self.epoch_id = epoch_id
        self._db: aiosqlite.Connection | None = None

    async def __aenter__(self) -> Scratch:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self.path)
        await self._db.executescript(_SCHEMA)
        await self._db.commit()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("scratch is not open")
        return self._db

    async def put_stage(self, name: str, obj: BaseModel) -> None:
        await self.db.execute(
            "INSERT OR REPLACE INTO stages VALUES (?, ?, ?)",
            (name, obj.model_dump_json(), datetime.now(UTC).isoformat()),
        )
        await self.db.commit()

    async def get_stage[T: BaseModel](self, name: str, schema: type[T]) -> T | None:
        cur = await self.db.execute("SELECT json FROM stages WHERE name = ?", (name,))
        row = await cur.fetchone()
        return schema.model_validate_json(row[0]) if row else None

    async def add_trace(self, role: str, kind: str, body: dict[str, Any]) -> None:
        await self.db.execute(
            "INSERT INTO traces (at, role, kind, body) VALUES (?, ?, ?, ?)",
            (datetime.now(UTC).isoformat(), role, kind, json.dumps(body, default=str)),
        )
        await self.db.commit()

    async def set(self, key: str, value: str) -> None:
        await self.db.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (key, value))
        await self.db.commit()

    async def export(self) -> dict[str, Any]:
        rows = await (await self.db.execute("SELECT name, json FROM stages")).fetchall()
        stages = {n: json.loads(j) for n, j in rows}
        traces = [
            {"seq": s, "at": a, "role": r, "kind": k, "body": json.loads(b)}
            for s, a, r, k, b in await (await self.db.execute("SELECT * FROM traces ORDER BY seq")).fetchall()
        ]
        kv = dict(await (await self.db.execute("SELECT key, value FROM kv")).fetchall())
        return {"epoch_id": self.epoch_id, "stages": stages, "traces": traces, "kv": kv}

    def wipe(self) -> None:
        for suffix in ("", "-wal", "-shm", "-journal"):
            Path(str(self.path) + suffix).unlink(missing_ok=True)


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()
