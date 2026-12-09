"""Build the running service from settings: store, spend ledger, model client, sandbox, epoch runner."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from turbopuffer import AsyncTurbopuffer

from research.bulk.registry import DocRegistry
from research.chat.room import RoomManager, RoomRunner
from research.chat.service import ConversationService, open_conversation_service
from research.config import Settings
from research.discovery import DiscoveryService, build_discovery
from research.embedder import HttpEmbedder, embedder_from_settings
from research.epoch import EpochRunner, Gates, LocalRecordSink, UnconfiguredGates
from research.gates import SandboxGates
from research.lab.escalation import check_lab_routing
from research.lab.lean_batch import LeanBatchQueue
from research.memory import VectorMemory
from research.models_client import ModelClient, Provider, Routing, build_providers
from research.prompting import PromptLibrary
from research.sandbox import LocalDirTransport, SandboxClient, SshTransport
from research.spend import Caps, PriceTable, SpendLedger
from research.store import Store
from research.verification import VerificationConfig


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
    discovery: DiscoveryService | None = None

    async def close(self) -> None:
        await self.rooms.stop_all()
        await self.conversations.close()
        if self.discovery is not None:
            await self.discovery.close()
        await self.ledger.close()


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
    return Store(client, embedder, namespace_prefix=settings.namespace_prefix, registry=registry)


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
) -> Runtime:
    store = store or build_store(settings)
    ledger = await SpendLedger(prices or PriceTable.load(), caps or Caps.load(),
                               settings.state_dir / "spend.sqlite").open()
    routing = routing or Routing.load()
    if routing.lab.enabled and (problems := check_lab_routing(routing)):
        raise RuntimeError("config/models.toml breaks the lab rules: " + "; ".join(problems))
    models = ModelClient(ledger, routing,
                         providers if providers is not None else build_providers(settings.provider_keys(),
                                                                         modal_urls=settings.modal_model_api_urls))
    prompts = PromptLibrary()
    sink = LocalRecordSink(settings.state_dir)
    sandbox_mode = "injected"
    if gates is None:
        gates, sandbox_mode = build_gates(settings)
    discovery = discovery or await build_discovery(settings, store, ledger=ledger)
    conversations = await open_conversation_service(settings.chat_db_url, settings.state_dir, store,
                                                    index_memory=settings.chat_memory_index)
    # Rooms get their own trace-free client on the same ledger and providers, so a room running
    # beside an epoch is never written into that epoch's trace.
    rooms = RoomManager(RoomRunner(ModelClient(ledger, models.routing, models.providers), prompts, conversations))
    runner = EpochRunner(store=store, models=models, prompts=prompts, sink=sink,
                         scratch_root=settings.state_dir / "scratch", repo_dir=settings.repo_dir,
                         gates=gates, memory=VectorMemory(store), discovery=discovery, conversations=conversations,
                         lean_queue=LeanBatchQueue(settings.state_dir / "lean-batch"))
    return Runtime(settings=settings, store=store, ledger=ledger, models=models, prompts=prompts, sink=sink,
                   runner=runner, sandbox_mode=sandbox_mode, conversations=conversations, rooms=rooms,
                   discovery=discovery)
