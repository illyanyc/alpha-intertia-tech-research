"""Interim ``LibraryClient`` over what exists today: Turbopuffer rows, the discovery log, and a local raw dir.

Turbopuffer holds chunk rows, not documents, so listing groups rows by ``key``. The grouped list is built by
one id-ordered scan per corpus (vectors and text excluded) and cached briefly. That is right for today's
corpora (thousands of rows); the bulk-ingest backend replaces it with an indexed catalog for the 1M-row case.
Raw files are read from ``raw_root`` by the row's ``file`` key and streamed; nothing here makes a URL public.
"""

from __future__ import annotations

import asyncio
import mimetypes
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from research.discovery.log import DiscoveryLog
from research.discovery.models import Limits
from research.library.client import JobActionRefused, RawFile
from research.library.models import (
    Chunk,
    DocumentDetail,
    DocumentPage,
    DocumentQuery,
    DocumentSummary,
    HopCounts,
    JobSpend,
    JobSummary,
    RawInfo,
    WantedPage,
)
from research.models import VECTOR_DIM
from research.store import CORPUS_NAMESPACES, Store, read, rows_of

SCAN_PAGE = 1000
SCAN_CAP_ROWS = 200_000
CACHE_S = 30.0
READ_BYTES = 1 << 16
_JOB_STATUS = {"running": "running", "ok": "done", "error": "failed"}


def doc_key(row: dict[str, Any]) -> str:
    return str(row.get("key") or str(row["id"]).rsplit("#", 1)[0])


def kind_of(row: dict[str, Any]) -> str:
    if row.get("kind") == "seed":
        return "seed"
    return "discovered" if row.get("discovery_run") or row.get("requested_by") else "bulk"


def _chunk_order(row: dict[str, Any]) -> tuple[int, int, str]:
    suffix = str(row["id"]).rsplit("#", 1)[-1]
    if row.get("modality") == "abstract":
        return (0, 0, suffix)
    return (1, int(suffix), "") if suffix.isdigit() else (2, 0, suffix)


class StoreLibraryClient:
    def __init__(self, store: Store, *, discovery_log: DiscoveryLog | None = None, limits: Limits | None = None,
                 raw_root: Path | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self._store = store
        self._log = discovery_log
        self._limits = limits or Limits()
        self._raw_root = raw_root.resolve() if raw_root else None
        self._clock = clock
        self._cache: dict[str, tuple[float, list[DocumentSummary]]] = {}

    # ------------------------------------------------------------------ documents

    def _raw_path(self, key: str | None) -> Path | None:
        if not key or self._raw_root is None:
            return None
        path = (self._raw_root / key).resolve()
        return path if path.is_relative_to(self._raw_root) and path.is_file() else None

    def _summary(self, corpus: str, key: str, rows: list[dict[str, Any]]) -> DocumentSummary:
        newest = sorted(rows, key=lambda r: str(r.get("ingested_at") or ""), reverse=True)
        # Abstract rows carry fields chunk rows may lack (authors, cited_by): take each field's first value.
        head: dict[str, Any] = {}
        for r in newest:
            for k, v in r.items():
                if v not in (None, "", []) and k not in head:
                    head[k] = v
        raw_key = next((str(r["file"]) for r in rows if r.get("file")), None)
        raw_path = self._raw_path(raw_key)
        raw = None
        if raw_path is not None and raw_key is not None:
            raw = RawInfo(key=raw_key, size=raw_path.stat().st_size,
                          content_type=mimetypes.guess_type(raw_path.name)[0] or "application/octet-stream")
        authors = head.get("authors")
        return DocumentSummary(
            doc_id=key, corpus=corpus, title=str(head.get("title") or key), year=head.get("year"),
            doi=head.get("doi"), url=head.get("url"), authors=list(authors) if isinstance(authors, list) else [],
            kind=kind_of(head), status="indexed",
            modality="chunk" if any(r.get("modality") != "abstract" for r in rows) else "abstract",
            rows=len(rows), license=head.get("license"), raw=raw, ingested_at=str(head.get("ingested_at") or ""),
        )

    async def _scan(self, corpus: str) -> list[DocumentSummary]:
        groups: dict[str, list[dict[str, Any]]] = {}
        last: str | None = None
        seen = 0
        while seen < SCAN_CAP_ROWS:
            kw: dict[str, Any] = {"filters": ("id", "Gt", last)} if last else {}
            resp = await read(self._store.ns(corpus), "query", rank_by=("id", "asc"), top_k=SCAN_PAGE,
                              exclude_attributes=["vector", "text"], **kw)
            rows = rows_of(resp)
            for row in rows:
                groups.setdefault(doc_key(row), []).append(row)
            seen += len(rows)
            if len(rows) < SCAN_PAGE:
                break
            last = str(rows[-1]["id"])
        docs = [self._summary(corpus, key, rows) for key, rows in groups.items()]
        docs.sort(key=lambda d: (d.ingested_at, d.doc_id), reverse=True)
        return docs

    async def _docs(self, corpus: str) -> list[DocumentSummary]:
        hit = self._cache.get(corpus)
        if hit and self._clock() - hit[0] < CACHE_S:
            return hit[1]
        docs = await self._scan(corpus)
        self._cache[corpus] = (self._clock(), docs)
        return docs

    @staticmethod
    def _corpora(corpus: str | None) -> list[str]:
        return [corpus] if corpus else list(CORPUS_NAMESPACES)

    async def list_documents(self, query: DocumentQuery) -> DocumentPage:
        docs = [d for c in self._corpora(query.corpus) for d in await self._docs(c)]
        if query.corpus is None:
            docs.sort(key=lambda d: (d.ingested_at, d.doc_id), reverse=True)
        q = query.q.strip().lower()
        if q:
            docs = [d for d in docs if q in d.title.lower() or q in (d.doi or "").lower() or q in d.doc_id.lower()]
        if query.kind:
            docs = [d for d in docs if d.kind == query.kind]
        if query.hop is not None:
            docs = [d for d in docs if d.hop == query.hop]
        if query.status:
            docs = [d for d in docs if d.status == query.status]
        if query.has_raw is not None:
            docs = [d for d in docs if (d.raw is not None) == query.has_raw]
        if query.license:
            docs = [d for d in docs if (d.license or "") == query.license]
        start = int(query.cursor) if query.cursor and query.cursor.isdigit() else 0
        end = start + query.limit
        return DocumentPage(items=docs[start:end], next_cursor=str(end) if end < len(docs) else None, total=len(docs))

    async def _rows(self, corpus: str, doc_id: str, include_vectors: bool) -> list[dict[str, Any]]:
        kw: dict[str, Any] = {"include_attributes": True} if include_vectors else {"exclude_attributes": ["vector"]}
        resp = await read(self._store.ns(corpus), "query", filters=("key", "Eq", doc_id), rank_by=("id", "asc"),
                          top_k=10_000, **kw)
        return rows_of(resp)

    async def get_document(self, doc_id: str, corpus: str | None, include_vectors: bool = False
                           ) -> DocumentDetail | None:
        for c in self._corpora(corpus):
            rows = await self._rows(c, doc_id, include_vectors)
            if not rows:
                continue
            rows.sort(key=_chunk_order)
            summary = self._summary(c, doc_id, rows)
            abstract = next((str(r.get("text") or "") for r in rows if r.get("modality") == "abstract"), None)
            chunks = [Chunk(id=str(r["id"]), modality=str(r.get("modality") or "chunk"), page=r.get("page"),
                            text=str(r.get("text") or r.get("caption") or ""),
                            vector_dim=len(r["vector"]) if isinstance(r.get("vector"), list) else VECTOR_DIM,
                            vector=r.get("vector") if include_vectors else None) for r in rows]
            cited_by = next((r["cited_by"] for r in rows if r.get("cited_by") is not None), None)
            return DocumentDetail(**summary.model_dump(), abstract=abstract, cited_by=cited_by,
                                  source_url=summary.url, chunks=chunks)
        return None

    async def raw(self, doc_id: str, corpus: str | None) -> RawFile | None:
        for c in self._corpora(corpus):
            rows = await self._rows(c, doc_id, False)
            raw_key = next((str(r["file"]) for r in rows if r.get("file")), None)
            path = self._raw_path(raw_key)
            if path is not None:
                return RawFile(filename=path.name, size=path.stat().st_size, body=_stream(path),
                               content_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        return None

    # ------------------------------------------------------------------ ingest

    async def jobs(self) -> list[JobSummary]:
        if self._log is None:
            return []
        rows = await (await self._log.db.execute(
            "SELECT r.run_id, r.corpus, r.query, r.requested_by, r.status, r.started_at, r.finished_at, r.dry_run, "
            "r.added, r.skipped, r.openalex_usd, r.detail, COALESCE(SUM(d.rows), 0) AS stored "
            "FROM runs r LEFT JOIN docs d ON d.run_id = r.run_id GROUP BY r.run_id "
            "ORDER BY r.started_at DESC LIMIT 50")).fetchall()
        return [self._job(dict(r)) for r in rows]

    def _job(self, r: dict[str, Any]) -> JobSummary:
        status = _JOB_STATUS.get(r["status"], "failed")
        counts = HopCounts(discovered=r["added"] + r["skipped"], kept=r["added"], pruned=r["skipped"],
                           fetched=r["added"], embedded=r["stored"], stored=r["stored"])
        usd = float(r["openalex_usd"] or 0)
        return JobSummary(
            job_id=r["run_id"], name=f"discovery: {r['query']}" + (" (dry run)" if r["dry_run"] else ""),
            corpus=r["corpus"], status=status, phase="core", counts={"0": counts},
            spend=JobSpend(openalex_usd=usd, total_usd=usd, cap_usd=self._limits.openalex_usd_per_day),
            started_at=r["started_at"], updated_at=r["finished_at"] or r["started_at"],
            last_error=(r["detail"] or None) if status == "failed" else None,
        )

    async def job(self, job_id: str) -> JobSummary | None:
        return next((j for j in await self.jobs() if j.job_id == job_id), None)

    async def pause_job(self, job_id: str) -> JobSummary:
        raise JobActionRefused("discovery runs finish in seconds and cannot be paused")

    async def resume_job(self, job_id: str) -> JobSummary:
        raise JobActionRefused("discovery runs finish in seconds and cannot be resumed")

    async def wanted(self, corpus: str | None, hop: int | None, limit: int, cursor: str | None) -> WantedPage:
        # Discovery does not record paywalled candidates; the bulk-ingest backend does.
        return WantedPage(items=[], next_cursor=None, total=0)


async def _stream(path: Path) -> AsyncIterator[bytes]:
    fh = await asyncio.to_thread(path.open, "rb")
    try:
        while chunk := await asyncio.to_thread(fh.read, READ_BYTES):
            yield chunk
    finally:
        await asyncio.to_thread(fh.close)
