"""``LibraryClient`` over the bulk-ingest backend: the document registry, the raw store, and the job store.

Used by the dashboard Library page whenever the store has a registry (production). Raw bytes are always
streamed through the local API, including from the private bucket: the page never sees a bucket URL.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from research.bulk.jobs import JobStore
from research.bulk.jobs import JobSummary as BulkJob
from research.bulk.rawstore import RawStore
from research.bulk.registry import DocRegistry, DocumentRecord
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
    WantedItem,
    WantedPage,
)
from research.store import Store

DEFAULT_CORPUS = "energy-grid"
KINDS = {"seed", "discovered", "bulk"}
PHASES = {"core", "hop1", "hop2", "fetch", "embed", "store"}


def _summary(d: DocumentRecord) -> dict:
    return {
        "doc_id": d.doc_id, "corpus": d.corpus, "title": d.title or d.doc_id, "year": d.year, "doi": d.doi,
        "url": d.url, "authors": d.authors, "venue": d.venue,
        "kind": d.kind if d.kind in KINDS else ("discovered" if d.kind else "seed"),
        "hop": d.hop, "status": d.status, "modality": "chunk" if d.modality == "chunk" else "abstract",
        "rows": d.rows, "license": d.license, "oa_status": d.oa_status,
        "raw": RawInfo(key=d.raw.key, sha256=d.raw.sha256 or None, size=d.raw.size,
                       content_type=d.raw.content_type) if d.raw else None,
        "ingested_at": d.ingested_at or "",
    }


def _job(j: BulkJob) -> JobSummary:
    return JobSummary(
        job_id=j.job_id, name=j.name, corpus=j.corpus, status=j.status,
        phase=j.phase if j.phase in PHASES else "store",
        counts={hop: HopCounts(**c.model_dump(exclude={"duplicate"})) for hop, c in j.counts.items()},
        spend=JobSpend(**j.spend.model_dump()), started_at=j.started_at or "", updated_at=j.updated_at or "",
        last_error=j.last_error,
    )


class BulkLibraryClient:
    def __init__(self, store: Store, registry: DocRegistry, raw: RawStore, jobs: JobStore) -> None:
        self.store = store
        self.registry = registry
        self.raw_store = raw
        self.job_store = jobs

    async def list_documents(self, query: DocumentQuery) -> DocumentPage:
        page = self.registry.list(query.corpus or DEFAULT_CORPUS, q=query.q or None, kind=query.kind, hop=query.hop,
                                  status=query.status, has_raw=query.has_raw, license=query.license,
                                  limit=query.limit, cursor=query.cursor)
        items = []
        for s in page.items:
            rec = self.registry.get(s.corpus, s.doc_id)
            if rec is not None:
                items.append(DocumentSummary(**_summary(rec)))
        return DocumentPage(items=items, next_cursor=page.next_cursor, total=page.total)

    async def get_document(self, doc_id: str, corpus: str | None, include_vectors: bool = False
                           ) -> DocumentDetail | None:
        corpus = corpus or DEFAULT_CORPUS
        rec = self.registry.get(corpus, doc_id)
        if rec is None:
            return None
        chunks = []
        for r in await self.store.chunks(corpus, doc_id, include_vectors=include_vectors):  # type: ignore[arg-type]
            vec = r.get("vector") if include_vectors else None
            chunks.append(Chunk(id=str(r["id"]), modality=str(r.get("modality") or "chunk"), page=r.get("page"),
                                text=str(r.get("text") or ""), vector_dim=768,
                                vector=[float(x) for x in vec] if vec else None))
        return DocumentDetail(**_summary(rec), abstract=rec.abstract, openalex_id=rec.openalex_id,
                              cited_by=rec.cited_by, source_url=rec.source_url, chunks=chunks)

    async def raw(self, doc_id: str, corpus: str | None) -> RawFile | None:
        rec = self.registry.get(corpus or DEFAULT_CORPUS, doc_id)
        if rec is None or rec.raw is None:
            return None
        data = await self.raw_store.get(rec.raw.key)

        async def body() -> AsyncIterator[bytes]:
            yield data

        return RawFile(filename=rec.raw.key.rsplit("/", 1)[-1], content_type=rec.raw.content_type, size=len(data),
                       body=body())

    async def jobs(self) -> list[JobSummary]:
        return [_job(j) for j in self.job_store.list_jobs()]

    async def job(self, job_id: str) -> JobSummary | None:
        j = self.job_store.summary(job_id)
        return _job(j) if j else None

    async def pause_job(self, job_id: str) -> JobSummary:
        j = self.job_store.summary(job_id)
        if j is None or j.status in ("done", "failed"):
            raise JobActionRefused(f"job {job_id} cannot be paused")
        self.job_store.set(job_id, status="paused")
        return _job(self.job_store.summary(job_id))  # type: ignore[arg-type]

    async def resume_job(self, job_id: str) -> JobSummary:
        j = self.job_store.summary(job_id)
        if j is None or j.status == "done":
            raise JobActionRefused(f"job {job_id} cannot be resumed")
        self.job_store.set(job_id, status="queued", last_error=None)
        return _job(self.job_store.summary(job_id))  # type: ignore[arg-type]

    async def wanted(self, corpus: str | None, hop: int | None, limit: int, cursor: str | None) -> WantedPage:
        page = self.registry.wanted(corpus or DEFAULT_CORPUS, hop=hop, limit=limit, cursor=cursor)
        return WantedPage(items=[WantedItem(doc_id=w.doc_id, doi=w.doi, title=w.title or w.doc_id, year=w.year,
                                            hop=w.hop, cited_by_kept=w.cited_by_kept, url=w.url) for w in page.items],
                          next_cursor=page.next_cursor, total=page.total)
