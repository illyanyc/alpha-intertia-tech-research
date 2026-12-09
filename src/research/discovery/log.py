"""What discovery did: one row per call and one per document added. SQLite, so daily limits survive restarts."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite

from research.discovery.models import AddedDoc, DiscoverResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, corpus TEXT NOT NULL, query TEXT NOT NULL, requested_by TEXT NOT NULL,
    epoch_id TEXT, day TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL,
    dry_run INTEGER NOT NULL, added INTEGER DEFAULT 0, skipped INTEGER DEFAULT 0,
    openalex_usd REAL DEFAULT 0, detail TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS docs (
    run_id TEXT NOT NULL, corpus TEXT NOT NULL, namespace TEXT NOT NULL, source_key TEXT NOT NULL,
    title TEXT NOT NULL, year INTEGER, source TEXT NOT NULL, url TEXT, license TEXT, modality TEXT NOT NULL,
    rows INTEGER NOT NULL, requested_by TEXT NOT NULL, day TEXT NOT NULL, fetched_at TEXT NOT NULL
);
"""


def _now() -> datetime:
    return datetime.now(UTC)


class DiscoveryLog:
    def __init__(self, db_path: Path) -> None:
        self._path = db_path
        self._db: aiosqlite.Connection | None = None

    async def open(self) -> DiscoveryLog:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self._path)
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(_SCHEMA)
        await self._db.commit()
        return self

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("discovery log is not open")
        return self._db

    async def _count(self, sql: str, *args: object) -> float:
        cur = await self.db.execute(sql, args)
        (value,) = await cur.fetchone()
        return value or 0

    async def calls_today(self) -> int:
        return int(await self._count("SELECT COUNT(*) FROM runs WHERE day = ? AND dry_run = 0",
                                     _now().date().isoformat()))

    async def calls_for_epoch(self, epoch_id: str) -> int:
        return int(await self._count("SELECT COUNT(*) FROM runs WHERE epoch_id = ?", epoch_id))

    async def docs_today(self) -> int:
        return int(await self._count("SELECT COUNT(*) FROM docs WHERE day = ?", _now().date().isoformat()))

    async def openalex_usd_today(self) -> float:
        return float(await self._count("SELECT SUM(openalex_usd) FROM runs WHERE day = ?",
                                       _now().date().isoformat()))

    async def start(self, run_id: str, corpus: str, query: str, requested_by: str, epoch_id: str | None,
                    dry_run: bool) -> None:
        now = _now()
        await self.db.execute(
            "INSERT INTO runs (run_id, corpus, query, requested_by, epoch_id, day, started_at, status, dry_run) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?)",
            (run_id, corpus, query, requested_by, epoch_id, now.date().isoformat(), now.isoformat(), int(dry_run)),
        )
        await self.db.commit()

    async def add_doc(self, run_id: str, corpus: str, namespace: str, doc: AddedDoc, requested_by: str,
                      fetched_at: str) -> None:
        await self.db.execute(
            "INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, corpus, namespace, doc.source_key, doc.title, doc.year, doc.source, doc.url, doc.license,
             doc.modality, doc.rows, requested_by, _now().date().isoformat(), fetched_at),
        )
        await self.db.commit()

    async def add_openalex_cost(self, run_id: str, usd: float) -> None:
        await self.db.execute("UPDATE runs SET openalex_usd = openalex_usd + ? WHERE run_id = ?", (usd, run_id))
        await self.db.commit()

    async def finish(self, run_id: str, status: str, result: DiscoverResult | None = None, detail: str = "") -> None:
        await self.db.execute(
            "UPDATE runs SET finished_at = ?, status = ?, added = ?, skipped = ?, detail = ? WHERE run_id = ?",
            (_now().isoformat(), status, len(result.added) if result else 0, len(result.skipped) if result else 0,
             detail[:2000], run_id),
        )
        await self.db.commit()

    async def recent(self, limit: int = 50) -> dict[str, list[dict[str, Any]]]:
        runs = await (await self.db.execute(
            "SELECT run_id, corpus, query, requested_by, epoch_id, started_at, finished_at, status, dry_run, added, "
            "skipped, detail FROM runs ORDER BY started_at DESC LIMIT ?", (limit,))).fetchall()
        docs = await (await self.db.execute(
            "SELECT run_id, corpus, namespace, source_key, title, year, source, url, license, modality, rows, "
            "requested_by, fetched_at FROM docs ORDER BY fetched_at DESC LIMIT ?", (limit,))).fetchall()
        return {"runs": [dict(r) for r in runs], "docs": [dict(d) for d in docs]}
