"""Scripted model providers and a ready-made runtime for agent tests. No network."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fakes import FakeEmbedder, FakeTurbopuffer, unit
from research.models import AddItemsRequest, ItemRow
from research.models_client import ModelClient, ProviderReply, Route, Routing
from research.spend import Caps, ModelPrice, PriceTable, SpendLedger
from research.store import Store

ROLE_MARKERS = {
    "research": "You are the research agent",
    "solver": "You are the solver",
    "formalizer": "You are the formalizer",
    "lean": "You are the Lean prover",
    "modeling": "You are the modeling agent",
    "engineering": "You are the engineering agent",
    "review": "You are the epoch reviewer",
    "developer": "You are the developer agent",
    "pi": "You are the PI",
    "validator": "You are a referee",
    "faculty": "You are the independent faculty reader",
}


def role_of(system: str) -> str:
    for role, marker in ROLE_MARKERS.items():
        if marker in system:
            return role
    raise AssertionError("unknown role in system prompt")


Responder = Callable[[str, str, str], Any]  # (role, system, user) -> dict | str


class ScriptedProvider:
    def __init__(self, name: str, respond: Responder) -> None:
        self.name = name
        self.respond = respond
        self.calls: list[dict[str, Any]] = []

    async def complete(self, *, model: str, system: str, user: str, max_tokens: int) -> ProviderReply:
        role = role_of(system)
        self.calls.append({"role": role, "model": model, "system": system, "user": user})
        out = self.respond(role, system, user)
        text = out if isinstance(out, str) else json.dumps(out)
        return ProviderReply(text=text, input_tokens=100, output_tokens=50, reasoning=f"thinking about {role}",
                             reasoning_kind="summarized")


def prices(confirmed: bool = True) -> PriceTable:
    return PriceTable(confirmed=confirmed, models={"fake-model": ModelPrice(provider="fake", input=1.0, output=2.0)})


def caps(**kw: Any) -> Caps:
    base = {"confirmed": True, "epoch_usd": 5.0, "day_usd": 20.0, "month_usd": 100.0, "epochs_per_day": 10}
    return Caps(**{**base, **kw})


def routing(max_tokens: int = 1000) -> Routing:
    roles = list(ROLE_MARKERS)
    return Routing(agents={r: Route(model="fake-model", max_tokens=max_tokens) for r in roles},
                   retries={"json_repair": 2, "research_queries": 2, "lean_attempts": 2, "notebook_attempts": 2})


async def ledger(tmp: Path, **cap_kw: Any) -> SpendLedger:
    return await SpendLedger(prices(), caps(**cap_kw), tmp / "spend.sqlite").open()


async def client(tmp: Path, respond: Responder, **cap_kw: Any) -> tuple[ModelClient, ScriptedProvider]:
    provider = ScriptedProvider("fake", respond)
    return ModelClient(await ledger(tmp, **cap_kw), routing(), {"fake": provider}), provider


async def seeded_store() -> tuple[Store, FakeTurbopuffer]:
    tp = FakeTurbopuffer()
    store = Store(tp, FakeEmbedder(default=1))
    await store.upsert(AddItemsRequest(corpus="negative-energy", source_key="ford1995", rows=[
        ItemRow(id="ford1995#0", modality="chunk", vector=unit(1), title="Ford and Roman 1995",
                text="Quantum inequalities bound the magnitude and duration of negative energy.", page=1,
                doi="10.1103/PhysRevD.51.4277"),
        ItemRow(id="ford1995#1", modality="chunk", vector=unit(2), title="Ford and Roman 1995",
                text="The Casimir effect gives a static negative energy density between plates.", page=4),
    ]))
    await store.upsert(AddItemsRequest(corpus="quantum", source_key="qc1", rows=[
        ItemRow(id="qc1#0", modality="chunk", vector=unit(1), title="Surface codes",
                text="Logical qubits need physical error rates below threshold.", page=2),
    ]))
    return store, tp
