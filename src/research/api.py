"""FastAPI control API. External callers use HTTP; agents call the same Store in-process."""

import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel
from turbopuffer import AsyncTurbopuffer

from research import redact
from research.config import Settings
from research.embedder import HttpEmbedder
from research.models import AddItemsRequest, AddItemsResponse, Corpus, ItemRecord, SearchRequest, SearchResponse
from research.store import CORPUS_NAMESPACES, Store

log = logging.getLogger("research.api")


class WarmRequest(BaseModel):
    corpora: list[Corpus] | None = None


class WarmResponse(BaseModel):
    namespaces: list[str]


def build_store(settings: Settings) -> Store:
    if settings.turbopuffer_api_key is None:
        raise RuntimeError("TURBOPUFFER_API_KEY is not set")
    client = AsyncTurbopuffer(
        api_key=settings.turbopuffer_api_key.get_secret_value(), region=settings.turbopuffer_region
    )
    embedder = HttpEmbedder(settings.embedder_url) if settings.embedder_url else None
    return Store(client, embedder, namespace_prefix=settings.namespace_prefix)


def create_app(settings: Settings | None = None, store: Store | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = settings or Settings.from_env()
        redact.install(cfg.secret_values())
        app.state.settings = cfg
        app.state.store = store or build_store(cfg)
        yield

    app = FastAPI(title="research", version="0.1.0", lifespan=lifespan)

    def get_store(request: Request) -> Store:
        return request.app.state.store

    def require_token(request: Request, authorization: Annotated[str | None, Header()] = None) -> None:
        cfg: Settings = request.app.state.settings
        if cfg.api_token is None:
            raise HTTPException(503, "RESEARCH_API_TOKEN is not configured")
        expected = f"Bearer {cfg.api_token.get_secret_value()}"
        if not authorization or not secrets.compare_digest(authorization.encode(), expected.encode()):
            raise HTTPException(401, "missing or invalid bearer token")

    StoreDep = Annotated[Store, Depends(get_store)]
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

    return app


def main() -> None:
    settings = Settings.from_env()
    uvicorn.run(create_app(settings), host=settings.bind_host, port=settings.port, log_level="info")
