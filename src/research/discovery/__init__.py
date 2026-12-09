"""Literature discovery from free sources into the Turbopuffer store, for every agent to search."""

from __future__ import annotations

import httpx

from research.config import Settings
from research.discovery.log import DiscoveryLog
from research.discovery.models import DiscoverRequest, DiscoverResult, DiscoveryConfig
from research.discovery.service import DiscoveryRefused, DiscoveryService
from research.discovery.sources import Http, RateLimiter, SourceKeys
from research.embedder import DocumentEmbedder, embedder_from_settings
from research.spend import SpendLedger
from research.store import Store

__all__ = [
    "DiscoverRequest", "DiscoverResult", "DiscoveryConfig", "DiscoveryRefused", "DiscoveryService", "build_discovery",
]
HTTP_TIMEOUT = httpx.Timeout(30.0, connect=10.0)


async def build_discovery(
    settings: Settings,
    store: Store,
    *,
    ledger: SpendLedger | None = None,
    embedder: DocumentEmbedder | None = None,
    client: httpx.AsyncClient | None = None,
    config: DiscoveryConfig | None = None,
) -> DiscoveryService:
    config = config or DiscoveryConfig.load()
    if embedder is None and settings.embedder_url:
        embedder = embedder_from_settings(settings)
    http = Http(
        client=client or httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=False),
        limiter=RateLimiter(config.rate),
        keys=SourceKeys(**settings.discovery_keys()),
    )
    log = await DiscoveryLog(settings.state_dir / "discovery.sqlite").open()
    return DiscoveryService(store=store, embedder=embedder, http=http, log=log, config=config, ledger=ledger)
