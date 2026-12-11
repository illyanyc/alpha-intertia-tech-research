"""HTTP routes for the Library page: the fixed library/ingest shape plus stats, in-document search and citations.

The fixed routes only call ``LibraryClient``; the extras read Turbopuffer and epoch records directly.
"""

from collections.abc import Sequence
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from turbopuffer import APIError

from research.epoch import LocalRecordSink
from research.library.client import JobActionRefused, LibraryClient
from research.library.models import DocumentDetail, DocumentPage, DocumentQuery, JobSummary, WantedPage
from research.models import TEXT_MODALITIES, SearchRequest
from research.store import CORPUS_NAMESPACES, HIDDEN_CORPORA, Store, read

RAW_BYTES_SCAN_LIMIT = 2000
RAW_HEADERS = {"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store, private",
               "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox",
               "Referrer-Policy": "no-referrer"}


class CorpusStats(BaseModel):
    corpus: str
    namespace: str
    documents: int
    with_raw: int
    chunks: int | None
    vectors: int | None
    raw_bytes: int | None


class LibraryStats(BaseModel):
    corpora: list[CorpusStats]
    documents: int
    chunks: int | None
    vectors: int | None
    raw_bytes: int | None


class SearchHit(BaseModel):
    doc_id: str
    corpus: str
    title: str
    year: int | None
    score: float
    chunk_id: str
    locator: str
    quote: str


class LibrarySearch(BaseModel):
    hits: list[SearchHit]
    vector_leg: bool


class Citation(BaseModel):
    epoch_id: str
    phenomenon: str
    started_at: str
    outcome: str | None
    section: str
    hit_id: str


def _total(a: int | None, b: int | None) -> int | None:
    return None if a is None or b is None else a + b


async def _count(store: Store, corpus: str, filters: Any = None) -> int | None:
    kw: dict[str, Any] = {"aggregate_by": {"n": ("Count",)}}
    if filters is not None:
        kw["filters"] = filters
    try:
        resp = await read(store.ns(corpus), "query", **kw)
    except APIError:
        return None
    aggs = resp.get("aggregations") if isinstance(resp, dict) else getattr(resp, "aggregations", None)
    return int((aggs or {}).get("n") or 0)


def library_router(auth: Sequence[Any]) -> APIRouter:
    router = APIRouter(dependencies=list(auth))

    def client(request: Request) -> LibraryClient:
        return request.app.state.library

    def store(request: Request) -> Store:
        return request.app.state.store

    ClientDep = Annotated[LibraryClient, Depends(client)]
    StoreDep = Annotated[Store, Depends(store)]

    def corpus_param(corpus: str | None) -> str | None:
        if corpus and corpus not in CORPUS_NAMESPACES:
            raise HTTPException(422, f"unknown corpus {corpus!r}")
        return corpus or None

    # ------------------------------------------------------------------ fixed shape

    @router.get("/library/documents")
    async def list_documents(lib: ClientDep, query: Annotated[DocumentQuery, Query()]) -> DocumentPage:
        corpus_param(query.corpus)
        return await lib.list_documents(query)

    @router.get("/library/documents/{doc_id:path}/raw")
    async def raw(doc_id: str, lib: ClientDep, corpus: str | None = None,
                  mode: Literal["stream", "url"] = "stream") -> StreamingResponse:
        if mode == "url":
            raise HTTPException(400, "raw files stream through this API only; no bucket URLs are handed out")
        f = await lib.raw(doc_id, corpus_param(corpus))
        if f is None:
            raise HTTPException(404, "no raw file stored for this document")
        safe = "".join(ch for ch in f.filename if ch.isalnum() or ch in "._-")[:120] or "raw"
        headers = {**RAW_HEADERS, "Content-Disposition": f'inline; filename="{safe}"', "Content-Length": str(f.size)}
        return StreamingResponse(f.body, media_type=f.content_type, headers=headers)

    @router.get("/library/documents/{doc_id:path}")
    async def get_document(doc_id: str, lib: ClientDep, corpus: str | None = None,
                           include_vectors: bool = False) -> DocumentDetail:
        doc = await lib.get_document(doc_id, corpus_param(corpus), include_vectors)
        if doc is None:
            raise HTTPException(404, "document not found")
        return doc

    @router.get("/ingest/jobs")
    async def jobs(lib: ClientDep) -> list[JobSummary]:
        return await lib.jobs()

    @router.get("/ingest/jobs/{job_id}")
    async def job(job_id: str, lib: ClientDep) -> JobSummary:
        found = await lib.job(job_id)
        if found is None:
            raise HTTPException(404, "job not found")
        return found

    async def _act(lib: LibraryClient, job_id: str, action: Literal["pause", "resume"]) -> JobSummary:
        if await lib.job(job_id) is None:
            raise HTTPException(404, "job not found")
        try:
            return await (lib.pause_job(job_id) if action == "pause" else lib.resume_job(job_id))
        except JobActionRefused as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/ingest/jobs/{job_id}/pause")
    async def pause_job(job_id: str, lib: ClientDep) -> JobSummary:
        return await _act(lib, job_id, "pause")

    @router.post("/ingest/jobs/{job_id}/resume")
    async def resume_job(job_id: str, lib: ClientDep) -> JobSummary:
        return await _act(lib, job_id, "resume")

    @router.get("/ingest/wanted")
    async def wanted(lib: ClientDep, corpus: str | None = None, hop: Annotated[int | None, Query(ge=0, le=2)] = None,
                     limit: Annotated[int, Query(ge=1, le=200)] = 50, cursor: str | None = None) -> WantedPage:
        return await lib.wanted(corpus_param(corpus), hop, limit, cursor)

    # ------------------------------------------------------------------ extras for the page

    @router.get("/library/stats")
    async def stats(lib: ClientDep, st: StoreDep) -> LibraryStats:
        out: list[CorpusStats] = []
        for corpus, namespace in CORPUS_NAMESPACES.items():
            if corpus in HIDDEN_CORPORA:
                continue
            docs = (await lib.list_documents(DocumentQuery(corpus=corpus, limit=1))).total
            raw_page = await lib.list_documents(DocumentQuery(corpus=corpus, has_raw=True, limit=200))
            raw_bytes: int | None = sum(d.raw.size for d in raw_page.items if d.raw)
            if raw_page.total > RAW_BYTES_SCAN_LIMIT:
                raw_bytes = None
            else:
                cursor = raw_page.next_cursor
                while cursor:
                    more = await lib.list_documents(DocumentQuery(corpus=corpus, has_raw=True, limit=200,
                                                                  cursor=cursor))
                    raw_bytes = (raw_bytes or 0) + sum(d.raw.size for d in more.items if d.raw)
                    cursor = more.next_cursor
            out.append(CorpusStats(
                corpus=corpus, namespace=namespace, documents=docs, with_raw=raw_page.total,
                vectors=await _count(st, corpus),
                chunks=await _count(st, corpus, ("modality", "In", sorted(TEXT_MODALITIES))), raw_bytes=raw_bytes))
        chunks: int | None = 0
        vectors: int | None = 0
        raw_total: int | None = 0
        for c in out:
            chunks, vectors, raw_total = _total(chunks, c.chunks), _total(vectors, c.vectors), _total(raw_total,
                                                                                                      c.raw_bytes)
        return LibraryStats(corpora=out, documents=sum(c.documents for c in out), chunks=chunks, vectors=vectors,
                            raw_bytes=raw_total)

    @router.get("/library/search")
    async def search(st: StoreDep, q: Annotated[str, Query(min_length=1, max_length=2000)], corpus: str | None = None,
                     mode: Literal["hybrid", "text"] = "hybrid",
                     limit: Annotated[int, Query(ge=1, le=50)] = 20) -> LibrarySearch:
        best: dict[tuple[str, str], SearchHit] = {}
        vector_leg = False
        for c in [corpus_param(corpus)] if corpus else list(CORPUS_NAMESPACES):
            resp = await st.search(SearchRequest(corpus=c, query=q, k=min(100, limit * 5)),
                                   lexical_only=mode == "text")
            vector_leg = vector_leg or resp.vector_leg
            for h in resp.hits:
                key = (c, h.id.rsplit("#", 1)[0])
                if key not in best or h.score > best[key].score:
                    best[key] = SearchHit(doc_id=key[1], corpus=c, title=h.title, year=h.year, score=h.score,
                                          chunk_id=h.id, locator=h.locator, quote=h.quote)
        hits = sorted(best.values(), key=lambda h: -h.score)[:limit]
        return LibrarySearch(hits=hits, vector_leg=vector_leg)

    @router.get("/library/citations")
    async def citations(request: Request, doc_id: Annotated[str, Query(min_length=1)],
                        limit: Annotated[int, Query(ge=1, le=2000)] = 500) -> list[Citation]:
        rt = request.app.state.runtime
        sink: LocalRecordSink | None = rt.sink if rt is not None else None
        if sink is None:
            return []
        prefix = doc_id + "#"
        out: list[Citation] = []
        for r in await sink.list_records(limit):
            def add(section: str, hit_id: str, r: Any = r) -> None:
                if hit_id.startswith(prefix):
                    out.append(Citation(epoch_id=r.epoch_id, phenomenon=r.spec.phenomenon,
                                        started_at=r.started_at.isoformat(), outcome=r.outcome, section=section,
                                        hit_id=hit_id))
            if r.pack:
                for section, hits in (("support", r.pack.support), ("contradict", r.pack.contradict),
                                      ("context", r.pack.context)):
                    for h in hits:
                        add(f"evidence: {section}", h.id)
            if r.card:
                for hid in r.card.supported_by:
                    add("card: supported by", hid)
                for hid in r.card.ruled_out_by:
                    add("card: ruled out by", hid)
        return out

    return router
