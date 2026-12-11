"""Build the running service from settings: store, spend ledger, model client, sandbox, epoch runner."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from turbopuffer import AsyncTurbopuffer

from research.billing import BillingMonitor, degraded_routing, probe
from research.bulk.jobs import core_progress
from research.bulk.registry import DocRegistry
from research.chat.audit import reconcile
from research.chat.broker import RoomBroker, RoomSettings
from research.chat.room import RoomManager, RoomRunner
from research.chat.service import ConversationService, open_conversation_service
from research.citations import manifest
from research.citations.agent import CitationAgent
from research.citations.db import CitationDB
from research.citations.identifiers import Fetcher, IdentifierResolver, http_fetcher
from research.citations.settings import CitationSettings
from research.config import Settings
from research.discovery import DiscoveryService, build_discovery
from research.embedder import HttpEmbedder, embedder_from_settings
from research.epoch import EpochRunner, Gates, LocalRecordSink, UnconfiguredGates
from research.gates import SandboxGates
from research.graph import GraphService, open_graph_service
from research.lab.escalation import check_lab_routing
from research.lab.lean_batch import LeanBatchQueue
from research.memory import VectorMemory
from research.models_client import ModelClient, Provider, Routing, build_providers
from research.prompting import PromptLibrary
from research.sandbox import LocalDirTransport, SandboxClient, SshTransport
from research.spend import Caps, PriceTable, SpendLedger
from research.store import Store
from research.verification import VerificationConfig

log = logging.getLogger("research.runtime")


@dataclass
class Runtime:
    settings: Settings
    store: Store
    ledger: SpendLedger
    models: ModelClient
    prompts: PromptLibrary
    sink: LocalRecordSink
    runner: EpochRunner
    sandbox_mode: str
    conversations: ConversationService
    rooms: RoomManager
    broker: RoomBroker
    discovery: DiscoveryService | None = None
    citations: CitationAgent | None = None
    citation_db: CitationDB | None = None
    graph: GraphService | None = None
    billing: BillingMonitor | None = None
    _sweeper: asyncio.Task[None] | None = None
    _auditor: asyncio.Task[None] | None = None

    def start_background(self) -> None:
        """The citation sweep, every ``sweep_interval_s``, while the API runs; one audit reconcile at start."""
        if self.citations is not None and self._sweeper is None:
            self._sweeper = asyncio.create_task(self._sweep_loop(), name="citation-sweep")
        if self.conversations.audit is not None and self._auditor is None:
            self._auditor = asyncio.create_task(self._audit_reconcile(), name="audit-reconcile")

    async def _audit_reconcile(self) -> None:
        """Re-send every stored conversation once (the writer skips what it has); retried until it succeeds."""
        assert self.conversations.audit is not None
        delay = 30.0
        while True:
            try:
                result = await reconcile(self.conversations.audit, self.conversations.db, self.conversations.files)
                log.info("audit reconcile: %s", result.model_dump())
                return
            except Exception:  # noqa: BLE001 - the writer may be restarting
                log.warning("audit reconcile failed; retrying in %.0fs", delay, exc_info=True)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 1800.0)

    async def _sweep_loop(self) -> None:
        assert self.citations is not None
        while True:
            await asyncio.sleep(self.citations.settings.sweep_interval_s)
            try:
                await self.sweep_citations()
            except Exception:  # noqa: BLE001 - the sweep retries next interval
                log.warning("citation sweep failed", exc_info=True)

    async def sweep_citations(self) -> dict[str, int]:
        if self.citations is None:
            return {"epochs": 0, "room_batches": 0}
        if self.citation_db is not None and await self.citation_db.get_cursor(manifest.BACKFILL_CURSOR) is None:
            await manifest.backfill(self.store, self.citation_db)
        return await self.citations.sweep(self.sink, self.conversations)

    async def probe_billing(self) -> dict[str, str]:
        """Probe every provider blocked for billing with a one-token request; clears those that answer."""
        if self.billing is None:
            return {}
        return await probe(self.billing, self.models.providers, self.base_routing, self.ledger)

    @property
    def base_routing(self) -> Routing:
        """The configured routing, even while a degraded epoch has swapped the shared client's."""
        return self.runner.base_routing or self.models.routing

    async def close(self) -> None:
        if self.graph is not None:
            self.graph.close()
        for task in (self._sweeper, self._auditor):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._sweeper = self._auditor = None
        await self.rooms.stop_all()
        await self.conversations.close()
        if self.discovery is not None:
            await self.discovery.close()
        if self.citation_db is not None:
            await self.citation_db.close()
        await self.ledger.close()


async def build_citations(settings: Settings, store: Store, prompts: PromptLibrary, sink: LocalRecordSink,
                          epoch_models: ModelClient, background_models: ModelClient,
                          fetcher: Fetcher | None) -> tuple[CitationAgent | None, CitationDB | None]:
    cfg = CitationSettings.load()
    if not cfg.enabled:
        return None, None
    db = await CitationDB(settings.state_dir / "citations.sqlite").open()
    store.add_upsert_listener(manifest.upsert_recorder(db))
    if await db.get_cursor(manifest.BACKFILL_CURSOR) is None:
        try:
            log.info("raw-file manifest: recorded %d existing sources", await manifest.backfill(store, db))
        except Exception:  # noqa: BLE001 - the sweep retries; until then uncatalogued sources fail the check
            log.warning("raw-file manifest backfill failed", exc_info=True)
    if fetcher is None and settings.citations_online and cfg.resolve.online:
        fetcher = http_fetcher(settings.discovery_contact_email, cfg.resolve.timeout_s)
    resolver = IdentifierResolver(db, cfg.resolve, fetcher)
    agent = CitationAgent(store=store, db=db, resolver=resolver, settings=cfg, prompts=prompts,
                          records_dir=sink.records, epoch_models=epoch_models, background_models=background_models)
    return agent, db


def build_embedder(settings: Settings) -> HttpEmbedder | None:
    return embedder_from_settings(settings)


def build_store(settings: Settings) -> Store:
    if settings.turbopuffer_api_key is None:
        raise RuntimeError("TURBOPUFFER_API_KEY is not set")
    client = AsyncTurbopuffer(
        api_key=settings.turbopuffer_api_key.get_secret_value(), region=settings.turbopuffer_region
    )
    embedder = build_embedder(settings)
    registry = DocRegistry(settings.state_dir / "library.sqlite")
    # Search explanations embed a few dozen sentences at once: the GPU endpoint when there is one.
    token = settings.embedder_token.get_secret_value() if settings.embedder_token else None
    explain = HttpEmbedder(settings.embedder_bulk_url, token=token) if settings.embedder_bulk_url else None
    return Store(client, embedder, namespace_prefix=settings.namespace_prefix, registry=registry,
                 explain_embedder=explain)


def build_gates(settings: Settings) -> tuple[Gates, str]:
    """SANDBOX_TRANSPORT=local (shared inbox dir) or ssh (sandbox droplet). Unset: nothing ships."""
    mode = os.environ.get("SANDBOX_TRANSPORT", "")
    notebooks = settings.state_dir / "notebooks"
    verification = VerificationConfig.load()
    if mode == "local":
        root = Path(os.environ.get("SANDBOX_ROOT", str(settings.state_dir / "sandbox")))
        return SandboxGates(SandboxClient(LocalDirTransport(root)), notebooks, verification=verification), "local"
    if mode == "ssh":
        transport = SshTransport(
            os.environ["SANDBOX_SSH_HOST"], os.environ.get("SANDBOX_REMOTE_ROOT", "/srv/sandbox/jobs"),
            identity=os.environ.get("SANDBOX_SSH_KEY"), staging=settings.state_dir / "sandbox-staging",
        )
        return SandboxGates(SandboxClient(transport, poll_s=2.0), notebooks, verification=verification), "ssh"
    return UnconfiguredGates(), "unconfigured"


async def build_runtime(
    settings: Settings,
    *,
    store: Store | None = None,
    providers: dict[str, Provider] | None = None,
    prices: PriceTable | None = None,
    caps: Caps | None = None,
    routing: Routing | None = None,
    gates: Gates | None = None,
    discovery: DiscoveryService | None = None,
    citation_fetcher: Fetcher | None = None,
    room_settings: RoomSettings | None = None,
) -> Runtime:
    store = store or build_store(settings)
    ledger = await SpendLedger(prices or PriceTable.load(), caps or Caps.load(),
                               settings.state_dir / "spend.sqlite").open()
    routing = routing or Routing.load()
    if routing.lab.enabled and (problems := check_lab_routing(routing)):
        raise RuntimeError("config/models.toml breaks the lab rules: " + "; ".join(problems))
    billing = BillingMonitor(settings.state_dir / "provider-billing.json")
    models = ModelClient(ledger, routing,
                         providers if providers is not None else build_providers(settings.provider_keys(),
                                                                         modal_urls=settings.modal_model_api_urls),
                         billing=billing)
    prompts = PromptLibrary()
    sink = LocalRecordSink(settings.state_dir)
    sandbox_mode = "injected"
    if gates is None:
        gates, sandbox_mode = build_gates(settings)
    discovery = discovery or await build_discovery(settings, store, ledger=ledger)
    conversations = await open_conversation_service(settings.chat_db_url, settings.state_dir, store,
                                                    index_memory=settings.chat_memory_index,
                                                    audit_socket=settings.audit_socket)
    # Rooms get their own trace-free client on the same ledger and providers, so a room running
    # beside an epoch is never written into that epoch's trace.
    background = ModelClient(ledger, models.routing, models.providers, billing=billing)
    citations, citation_db = await build_citations(settings, store, prompts, sink, models, background,
                                                   citation_fetcher)
    rooms = RoomManager(RoomRunner(background, prompts, conversations, citations, store=store))
    broker = RoomBroker(rooms, room_settings or RoomSettings.load())
    graph = open_graph_service(settings.state_dir, store)
    runner = EpochRunner(store=store, models=models, prompts=prompts, sink=sink,
                         scratch_root=settings.state_dir / "scratch", repo_dir=settings.repo_dir,
                         gates=gates, memory=VectorMemory(store), discovery=discovery, conversations=conversations,
                         lean_queue=LeanBatchQueue(settings.state_dir / "lean-batch"), citations=citations,
                         graph=graph, rooms=broker,
                         core_progress=partial(core_progress, settings.state_dir / "ingest.sqlite"),
                         degraded_routing=lambda: degraded_routing(routing, ledger, {"anthropic", *billing.blocked}),
                         base_routing=routing)
    return Runtime(settings=settings, store=store, ledger=ledger, models=models, prompts=prompts, sink=sink,
                   runner=runner, sandbox_mode=sandbox_mode, conversations=conversations, rooms=rooms,
                   broker=broker,
                   discovery=discovery, citations=citations, citation_db=citation_db, graph=graph, billing=billing)
