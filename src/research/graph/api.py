"""HTTP routes for the graph view and for callers outside the epoch process. All read-only.

Every response carries the reminder that graph output is a hint, not evidence.
"""

from collections.abc import Sequence
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from research.graph.claims import ClaimView
from research.graph.nightly import GraphJobRequest, GraphJobResult, GraphJobs, GraphJobTrigger
from research.graph.service import (
    NOT_EVIDENCE,
    BridgeResult,
    ClusterView,
    ExpandResult,
    Gap,
    GraphNotBuilt,
    GraphService,
    GraphStatus,
    GraphView,
    NeighborKind,
    UnknownNode,
    ViewNode,
    WorkRef,
)
from research.models import Corpus, Hit


class PriorArtRequest(BaseModel):
    corpus: Corpus
    text: str = Field(min_length=3, max_length=4000)
    k: int = Field(default=8, ge=1, le=30)


class ExpandRequest(BaseModel):
    hits: list[Hit] = Field(max_length=200)
    k: int = Field(default=10, ge=0, le=50)


class Listing[T](BaseModel):
    items: list[T]
    note: str = NOT_EVIDENCE


def graph_router(auth: Sequence[Any]) -> APIRouter:
    router = APIRouter(prefix="/graph", dependencies=list(auth))

    def service(request: Request) -> GraphService:
        svc = getattr(request.app.state, "graph", None)
        if svc is None:
            raise HTTPException(503, "graph is not configured")
        return svc

    Svc = Annotated[GraphService, Depends(service)]

    def guarded[R](fn: Any, *args: Any, **kwargs: Any) -> R:
        try:
            return fn(*args, **kwargs)
        except GraphNotBuilt as exc:
            raise HTTPException(409, str(exc)) from exc
        except UnknownNode as exc:
            raise HTTPException(404, str(exc.args[0] if exc.args else exc)) from exc

    @router.get("/status")
    def status(svc: Svc) -> GraphStatus:
        return svc.status()

    @router.get("/search")
    def search(svc: Svc, q: Annotated[str, Query(min_length=1, max_length=300)],
               limit: Annotated[int, Query(ge=1, le=50)] = 20, corpus: str | None = None) -> Listing[ViewNode]:
        return Listing(items=guarded(svc.search_nodes, q, limit, corpus))

    @router.get("/neighbourhood")
    def neighbourhood(svc: Svc, node: Annotated[str, Query(min_length=1, max_length=200)],
                      limit: Annotated[int, Query(ge=5, le=200)] = 60) -> GraphView:
        return guarded(svc.neighbourhood, node, limit)

    @router.get("/neighbors/{work_id}")
    def neighbors(svc: Svc, work_id: str, kind: NeighborKind = "cites",
                  limit: Annotated[int, Query(ge=1, le=100)] = 20) -> Listing[WorkRef]:
        return Listing(items=guarded(svc.neighbors, work_id, kind, limit))

    @router.get("/clusters")
    def clusters(svc: Svc, limit: Annotated[int, Query(ge=1, le=500)] = 50,
                 corpus: str | None = None) -> Listing[ClusterView]:
        return Listing(items=guarded(svc.clusters, limit, corpus))

    @router.get("/bridges")
    def bridges(svc: Svc, a: Annotated[str, Query(min_length=1, max_length=200)],
                c: Annotated[str, Query(min_length=1, max_length=200)],
                limit: Annotated[int, Query(ge=1, le=50)] = 10) -> BridgeResult:
        return guarded(svc.bridges, a, c, limit)

    @router.get("/gaps")
    def gaps(svc: Svc, concept: str | None = None, cluster: int | None = None,
             n: Annotated[int, Query(ge=1, le=200)] = 20) -> Listing[Gap]:
        return Listing(items=guarded(svc.gaps, concept=concept, cluster=cluster, n=n))

    @router.get("/claims")
    def claims(svc: Svc, concept: str | None = None, q: str | None = None, corpus: str | None = None,
               limit: Annotated[int, Query(ge=1, le=200)] = 20) -> Listing[ClaimView]:
        return Listing(items=svc.claim_history(concept=concept, text=q, corpus=corpus, limit=limit))

    @router.post("/expand")
    def expand(svc: Svc, req: ExpandRequest) -> ExpandResult:
        return guarded(svc.expand, req.hits, req.k)

    def jobs(request: Request) -> GraphJobs:
        jobs_ = getattr(request.app.state, "graph_jobs", None)
        if jobs_ is None:
            raise HTTPException(503, "graph jobs are not configured")
        return jobs_

    Jobs = Annotated[GraphJobs, Depends(jobs)]

    @router.post("/jobs")
    async def trigger_job(jobs_: Jobs, req: GraphJobRequest) -> GraphJobTrigger:
        """Start the graph job in the background (the scheduler calls this); returns at once."""
        return jobs_.trigger(req)

    @router.get("/jobs")
    def job_status(jobs_: Jobs) -> GraphJobResult | None:
        return jobs_.running or jobs_.last()

    @router.post("/prior-art")
    async def prior_art(svc: Svc, req: PriorArtRequest) -> Listing[WorkRef]:
        try:
            return Listing(items=await svc.prior_art(req.corpus, req.text, req.k))
        except GraphNotBuilt as exc:
            raise HTTPException(409, str(exc)) from exc

    return router
