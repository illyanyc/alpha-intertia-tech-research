"""FastAPI control API. External callers use HTTP; agents call the same Store in-process."""

import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field, SecretStr

from research import redact
from research.config import Settings
from research.models import AddItemsRequest, AddItemsResponse, Corpus, ItemRecord, SearchRequest, SearchResponse
from research.runtime import Runtime, build_runtime
from research.store import CORPUS_NAMESPACES, Store

log = logging.getLogger("research.api")


class WarmRequest(BaseModel):
    corpora: list[Corpus] | None = None


class WarmResponse(BaseModel):
    namespaces: list[str]


class ReviewCompleteRequest(BaseModel):
    epoch_id: str = Field(min_length=1, max_length=100)
    system: str = Field(max_length=200_000)
    user: str = Field(max_length=400_000)


class ReviewCompleteResponse(BaseModel):
    text: str


def _check_bearer(token: SecretStr | None, authorization: str | None, name: str) -> None:
    if token is None:
        raise HTTPException(503, f"{name} is not configured")
    expected = f"Bearer {token.get_secret_value()}"
    if not authorization or not secrets.compare_digest(authorization.encode(), expected.encode()):
        raise HTTPException(401, "missing or invalid bearer token")


def create_app(
    settings: Settings | None = None, store: Store | None = None, runtime: Runtime | None = None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = settings or Settings.from_env()
        redact.install(cfg.secret_values())
        app.state.settings = cfg
        rt = runtime
        if rt is None and store is None:
            rt = await build_runtime(cfg)
        app.state.runtime = rt
        app.state.store = rt.store if rt else store
        try:
            yield
        finally:
            if rt is not None and runtime is None:
                await rt.close()

    app = FastAPI(title="research", version="0.1.0", lifespan=lifespan)

    def get_store(request: Request) -> Store:
        return request.app.state.store

    def get_runtime(request: Request) -> Runtime:
        rt = request.app.state.runtime
        if rt is None:
            raise HTTPException(503, "epoch runtime is not configured")
        return rt

    def require_token(request: Request, authorization: Annotated[str | None, Header()] = None) -> None:
        _check_bearer(request.app.state.settings.api_token, authorization, "RESEARCH_API_TOKEN")

    def require_reviewer(request: Request, authorization: Annotated[str | None, Header()] = None) -> None:
        _check_bearer(request.app.state.settings.reviewer_token, authorization, "RESEARCH_REVIEWER_TOKEN")

    StoreDep = Annotated[Store, Depends(get_store)]
    RuntimeDep = Annotated[Runtime, Depends(get_runtime)]
    auth = [Depends(require_token)]

    @app.get("/healthz")
    async def healthz() -> dict[str, object]:
        return {"ok": True, "corpora": CORPUS_NAMESPACES}

    @app.post("/items", dependencies=auth)
    async def add_items(req: AddItemsRequest, store: StoreDep) -> AddItemsResponse:
        return await store.upsert(req)

    @app.get("/items/{item_id:path}", dependencies=auth)
    async def get_item(item_id: str, corpus: Corpus, store: StoreDep) -> ItemRecord:
        record = await store.get(corpus, item_id)
        if record is None:
            raise HTTPException(404, "item not found")
        return record

    @app.post("/search", dependencies=auth)
    async def search(req: SearchRequest, store: StoreDep) -> SearchResponse:
        return await store.search(req)

    @app.post("/warm", dependencies=auth)
    async def warm(req: WarmRequest, store: StoreDep) -> WarmResponse:
        return WarmResponse(namespaces=await store.warm(req.corpora))

    @app.post("/internal/review/complete", dependencies=[Depends(require_reviewer)])
    async def review_complete(req: ReviewCompleteRequest, rt: RuntimeDep) -> ReviewCompleteResponse:
        """Model proxy for the keyless reviewer process. The role is fixed to `review`, and the call
        is reserved against the caps like any other; the reviewer cannot choose a model or raise spend."""
        completion = await rt.models.complete(f"review:{req.epoch_id}", "review", req.system, req.user)
        return ReviewCompleteResponse(text=completion.text)

    return app


def main() -> None:
    settings = Settings.from_env()
    uvicorn.run(create_app(settings), host=settings.bind_host, port=settings.port, log_level="info")
