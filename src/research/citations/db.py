"""``state/citations.sqlite``: reports, the raw-file manifest, identifier metadata, judged claims,
and per-room cursors. One connection, serialized by a lock."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import aiosqlite

from research.citations.models import CitationReport, FlaggedClaim, SupportVerdict

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    report_id TEXT PRIMARY KEY,
    artifact_kind TEXT NOT NULL,
    artifact_key TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL,
    epoch_id TEXT,
    conversation_id TEXT,
    checker_version INTEGER NOT NULL,
    passed INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    body TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reports_key ON reports (artifact_key, created_at);
CREATE INDEX IF NOT EXISTS reports_epoch ON reports (epoch_id);
CREATE TABLE IF NOT EXISTS manifest (
    corpus TEXT NOT NULL,
    source_key TEXT NOT NULL,
    file TEXT, url TEXT, doi TEXT, arxiv_id TEXT, content_hash TEXT,
    origin TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (corpus, source_key)
);
CREATE TABLE IF NOT EXISTS metadata (
    identifier TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    body TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS judgments (
    claim_hash TEXT PRIMARY KEY,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cursors (
    name TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

MANIFEST_FIELDS = ("file", "url", "doi", "arxiv_id", "content_hash")


def _now() -> str:
    return datetime.now(UTC).isoformat()


class CitationDB:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._db: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def open(self) -> CitationDB:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The API and the bulk worker both write the manifest: wait on the other's lock instead of failing.
        self._db = await aiosqlite.connect(self.path, timeout=30)
        await self._db.execute("PRAGMA journal_mode=WAL")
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
            raise RuntimeError("citation db is not open")
        return self._db

    async def _exec(self, sql: str, args: tuple[Any, ...] = ()) -> None:
        async with self._lock:
            await self.db.execute(sql, args)
            await self.db.commit()

    async def _rows(self, sql: str, args: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        async with self._lock:
            cur = await self.db.execute(sql, args)
            return list(await cur.fetchall())

    # ------------------------------------------------------------------ manifest

    async def record_source(self, corpus: str, source_key: str, attrs: dict[str, Any], origin: str) -> None:
        values = tuple(str(attrs[f]) if attrs.get(f) is not None else None for f in MANIFEST_FIELDS)
        await self._exec(
            "INSERT INTO manifest (corpus, source_key, file, url, doi, arxiv_id, content_hash, origin, recorded_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (corpus, source_key) DO UPDATE SET "
            "file = excluded.file, url = excluded.url, doi = excluded.doi, arxiv_id = excluded.arxiv_id, "
            "content_hash = excluded.content_hash, recorded_at = excluded.recorded_at",
            (corpus, source_key, *values, origin, _now()),
        )

    async def in_manifest(self, corpus: str, source_key: str) -> bool:
        rows = await self._rows("SELECT 1 FROM manifest WHERE corpus = ? AND source_key = ?", (corpus, source_key))
        return bool(rows)

    async def manifest_size(self) -> int:
        rows = await self._rows("SELECT COUNT(*) FROM manifest")
        return int(rows[0][0])

    # ------------------------------------------------------------------ identifier metadata

    async def get_metadata(self, identifier: str, not_found_ttl_days: int) -> tuple[str, dict[str, Any]] | None:
        rows = await self._rows("SELECT status, body, fetched_at FROM metadata WHERE identifier = ?", (identifier,))
        if not rows:
            return None
        status, body, fetched_at = rows[0]
        if status == "not_found" and datetime.fromisoformat(fetched_at) < datetime.now(UTC) - timedelta(
                days=not_found_ttl_days):
            return None
        return status, json.loads(body)

    async def put_metadata(self, identifier: str, status: str, body: dict[str, Any]) -> None:
        await self._exec("INSERT OR REPLACE INTO metadata VALUES (?, ?, ?, ?)",
                         (identifier, status, json.dumps(body), _now()))

    # ------------------------------------------------------------------ judged claims

    async def get_judgment(self, claim_hash: str) -> SupportVerdict | None:
        rows = await self._rows("SELECT body FROM judgments WHERE claim_hash = ?", (claim_hash,))
        return SupportVerdict.model_validate_json(rows[0][0]) if rows else None

    async def put_judgment(self, claim_hash: str, verdict: SupportVerdict) -> None:
        await self._exec("INSERT OR REPLACE INTO judgments VALUES (?, ?, ?)",
                         (claim_hash, verdict.model_dump_json(), _now()))

    # ------------------------------------------------------------------ reports

    async def save_report(self, report: CitationReport) -> None:
        await self._exec(
            "INSERT OR REPLACE INTO reports VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (report.report_id, report.artifact_kind, report.artifact_key, report.artifact_sha256, report.epoch_id,
             report.conversation_id, report.checker_version, int(report.passed), report.created_at.isoformat(),
             report.model_dump_json()),
        )

    async def cached_report(self, artifact_key: str, sha: str, checker_version: int) -> CitationReport | None:
        rows = await self._rows(
            "SELECT body FROM reports WHERE artifact_key = ? AND artifact_sha256 = ? AND checker_version = ? "
            "ORDER BY created_at DESC LIMIT 1", (artifact_key, sha, checker_version))
        return CitationReport.model_validate_json(rows[0][0]) if rows else None

    async def report(self, report_id: str) -> CitationReport | None:
        rows = await self._rows("SELECT body FROM reports WHERE report_id = ?", (report_id,))
        return CitationReport.model_validate_json(rows[0][0]) if rows else None

    async def latest_for(self, artifact_key: str) -> CitationReport | None:
        rows = await self._rows("SELECT body FROM reports WHERE artifact_key = ? ORDER BY created_at DESC LIMIT 1",
                                (artifact_key,))
        return CitationReport.model_validate_json(rows[0][0]) if rows else None

    async def latest_reports(self, limit: int = 50) -> list[CitationReport]:
        """The newest report per artifact, newest first."""
        rows = await self._rows(
            "SELECT body FROM reports r WHERE created_at = (SELECT MAX(created_at) FROM reports x "
            "WHERE x.artifact_key = r.artifact_key) ORDER BY created_at DESC LIMIT ?", (limit,))
        return [CitationReport.model_validate_json(b) for (b,) in rows]

    async def flagged(self, limit: int = 100, *, blocking_only: bool = False) -> list[FlaggedClaim]:
        out: list[FlaggedClaim] = []
        for report in await self.latest_reports(limit=500):
            if report.artifact_kind == "epoch":
                continue  # its claims are already listed under the stage artifacts
            # Room messages are advisory (research.chat.room): they are listed, never counted as blocking.
            advisory = report.artifact_kind == "chat"
            for claim in report.flagged():
                blocked = claim.blocked and not advisory
                if blocking_only and not blocked:
                    continue
                out.append(FlaggedClaim(
                    report_id=report.report_id, artifact_kind=report.artifact_kind,
                    artifact_key=report.artifact_key, epoch_id=report.epoch_id,
                    conversation_id=report.conversation_id, created_at=report.created_at, claim_id=claim.claim_id,
                    text=claim.text[:600], citations=claim.citations,
                    support=claim.support.label if claim.support else None,
                    codes=sorted({i.code for i in claim.issues}), blocking=blocked,
                ))
                if len(out) >= limit:
                    return out
        return out

    # ------------------------------------------------------------------ cursors

    async def get_cursor(self, name: str) -> str | None:
        rows = await self._rows("SELECT value FROM cursors WHERE name = ?", (name,))
        return rows[0][0] if rows else None

    async def set_cursor(self, name: str, value: str) -> None:
        await self._exec("INSERT OR REPLACE INTO cursors VALUES (?, ?)", (name, value))
