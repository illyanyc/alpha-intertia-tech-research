"""Read endpoints for the dashboard Library page, and ingest-job control.

    GET  /library/documents                    list with filters and keyset paging
    GET  /library/documents/{doc_id}           detail with chunks (vectors on request)
    GET  /library/documents/{doc_id}/raw       stream (local store) or 307 to a 15-minute presigned URL (S3)
    GET  /ingest/jobs, /ingest/jobs/{job_id}   progress, counts per hop, spend against the ingest cap
    POST /ingest/jobs/{job_id}/pause|resume
    GET  /ingest/wanted                        paywalled papers we could not legitimately retrieve
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel

from research.bulk.jobs import JobStore, JobSummary
from research.bulk.rawstore import RawStore, raw_store_from_settings
from research.bulk.registry import DocRegistry, DocumentPage, DocumentRecord, WantedPage
from research.models import Corpus


class ChunkView(BaseModel):
    id: str
    modality: str
    page: int | None = None
    text: str
    vector_dim: int
    vector: list[float] | None = None


class DocumentDetail(DocumentRecord):
    chunks: list[ChunkView]


@dataclass
class LibraryContext:
    registry: DocRegistry
    raw: RawStore
    jobs: JobStore


def library_context(request: Request) -> LibraryContext:
    ctx = getattr(request.app.state, "library", None)
    if ctx is None:
        settings = request.app.state.settings
        store = getattr(request.app.state, "store", None)
        registry = getattr(store, "registry", None) or DocRegistry(settings.state_dir / "library.sqlite")
        ctx = LibraryContext(registry=registry, raw=raw_store_from_settings(settings),
                             jobs=JobStore(settings.state_dir / "ingest.sqlite"))
        request.app.state.library = ctx
    return ctx


def library_router(auth: Sequence[Any]) -> APIRouter:
    router = APIRouter(dependencies=list(auth))
    Ctx = Annotated[LibraryContext, Depends(library_context)]

    @router.get("/library/documents")
    async def list_documents(
        ctx: Ctx, corpus: Corpus = "energy-grid", q: str | None = None,
        kind: Literal["seed", "discovered", "bulk"] | None = None, hop: int | None = None,
        status: Literal["indexed", "wanted", "failed"] | None = None, has_raw: bool | None = None,
        license: str | None = None, limit: int = 50, cursor: str | None = None,
    ) -> DocumentPage:
        return ctx.registry.list(corpus, q=q, kind=kind, hop=hop, status=status, has_raw=has_raw, license=license,
                                 limit=limit, cursor=cursor)

    @router.get("/library/documents/{doc_id:path}/raw", response_model=None)
    async def raw_file(doc_id: str, ctx: Ctx, corpus: Corpus = "energy-grid",
                       mode: Literal["stream", "url"] = "stream") -> Response:
        rec = ctx.registry.get(corpus, doc_id)
        if rec is None or rec.raw is None:
            raise HTTPException(404, "document has no raw file")
        signed = await ctx.raw.signed_url(rec.raw.key)
        if mode == "url":
            if signed is None:
                url = f"/library/documents/{quote(doc_id, safe='')}/raw?corpus={corpus}"
                return JSONResponse({"url": url, "expires_at": None})
            return JSONResponse({"url": signed.url, "expires_at": signed.expires_at.isoformat()})
        if signed is not None:
            return RedirectResponse(signed.url, status_code=307, headers={"Cache-Control": "no-store"})
        data = await ctx.raw.get(rec.raw.key)
        name = rec.raw.key.rsplit("/", 1)[-1]
        return Response(data, media_type=rec.raw.content_type, headers={
            "Content-Disposition": f'inline; filename="{name}"', "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff"})

    @router.get("/library/documents/{doc_id:path}")
    async def document(doc_id: str, request: Request, ctx: Ctx, corpus: Corpus = "energy-grid",
                       include_vectors: bool = False) -> DocumentDetail:
        rec = ctx.registry.get(corpus, doc_id)
        if rec is None:
            raise HTTPException(404, "document not found")
        chunks: list[ChunkView] = []
        store = getattr(request.app.state, "store", None)
        if store is not None:
            for r in await store.chunks(corpus, doc_id, include_vectors=include_vectors):
                vec = r.get("vector") if include_vectors else None
                chunks.append(ChunkView(id=str(r["id"]), modality=r.get("modality", "chunk"), page=r.get("page"),
                                        text=str(r.get("text") or ""), vector_dim=768,
                                        vector=[float(x) for x in vec] if vec else None))
        return DocumentDetail(**rec.model_dump(), chunks=chunks)

    @router.get("/ingest/jobs")
    async def list_jobs(ctx: Ctx, limit: int = 50) -> list[JobSummary]:
        return ctx.jobs.list_jobs(min(max(limit, 1), 200))

    @router.get("/ingest/jobs/{job_id}")
    async def get_job(job_id: str, ctx: Ctx) -> JobSummary:
        job = ctx.jobs.summary(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return job

    @router.post("/ingest/jobs/{job_id}/pause")
    async def pause_job(job_id: str, ctx: Ctx) -> JobSummary:
        if ctx.jobs.summary(job_id) is None:
            raise HTTPException(404, "job not found")
        ctx.jobs.set(job_id, status="paused")
        return ctx.jobs.summary(job_id)  # type: ignore[return-value]

    @router.post("/ingest/jobs/{job_id}/resume")
    async def resume_job(job_id: str, ctx: Ctx) -> JobSummary:
        if ctx.jobs.summary(job_id) is None:
            raise HTTPException(404, "job not found")
        ctx.jobs.set(job_id, status="queued", last_error=None)
        return ctx.jobs.summary(job_id)  # type: ignore[return-value]

    @router.get("/ingest/wanted")
    async def wanted(ctx: Ctx, corpus: Corpus = "energy-grid", hop: int | None = None, limit: int = 50,
                     cursor: str | None = None) -> WantedPage:
        return ctx.registry.wanted(corpus, hop=hop, limit=limit, cursor=cursor)

    return router
