"""Shared dependencies for every agent call."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, create_model

from research.chat.broker import RoomBroker, RoomRefused
from research.chat.models import OpenRoom
from research.discovery.service import DiscoveryService
from research.discovery.tool import run_tool
from research.graph.service import GraphService
from research.library_tools import MAX_ROUNDS, Library, LibraryActions, Trace
from research.models import Corpus, EvidencePack, Hit, Lesson, MechanismCard
from research.models_client import ModelClient
from research.prompting import PromptContext, PromptLibrary, messages_within
from research.refdata import catalog_for
from research.spend import estimate_tokens
from research.store import Store

# A round's library results are cut to this many characters (about 24k tokens) before they join the prompt.
LIBRARY_ROUND_CHARS = 96_000
LIBRARY_FIELD = (
    "Optional library tools. 'searches' searches every paper namespace (this topic's first; set 'corpora' to "
    "narrow, 'rank': 'merged' to interleave by score); 'reads' returns a paper's full stored text (abstract and "
    "metadata for abstract-only papers), in parts. The results come back and you are called again: give your "
    "best answer now and refine it then. Every hit you are shown may be cited like the evidence pack. Leave empty "
    "when you have what you need."
)


def with_library[T: BaseModel](schema: type[T]) -> type[T]:
    return create_model(schema.__name__, __base__=schema,
                        library_tools=(LibraryActions | None, Field(default=None, description=LIBRARY_FIELD)))

log = logging.getLogger("research.agents")


@dataclass(slots=True)
class AgentDeps:
    epoch_id: str
    store: Store
    models: ModelClient
    prompts: PromptLibrary
    lessons: list[Lesson] = field(default_factory=list)
    prior_failures: list[str] = field(default_factory=list)
    discovery: DiscoveryService | None = None
    graph: GraphService | None = None
    rooms: RoomBroker | None = None
    library: Library | None = None
    trace_tool: Trace | None = None  # records each search and read in the epoch trace
    pack_of: Callable[[], EvidencePack | None] | None = None  # the epoch's evidence pack, once research made it
    found: dict[str, Hit] = field(default_factory=dict)  # every hit an agent was shown through the library

    def admit(self, hits: list[Hit], ctx: PromptContext | None = None) -> None:
        """Hits an agent was shown become citable: they join the evidence pack (as context) and ``found``."""
        packs = [p for p in (self.pack_of() if self.pack_of else None,
                             ctx.scratch if ctx is not None and isinstance(ctx.scratch, EvidencePack) else None) if p]
        for hit in hits:
            self.found.setdefault(hit.id, hit.model_copy(update={"match": None}))
        for pack in {id(p): p for p in packs}.values():
            have = pack.hit_ids()
            pack.context.extend(h for h in self.found.values() if h.id not in have)

    async def context(self, corpus: Corpus, phenomenon: str, **extra: object) -> PromptContext:
        return PromptContext(
            corpus=corpus,
            namespace=self.store.namespace_name(corpus),
            phenomenon=phenomenon,
            budget=await self.models.ledger.budget(self.epoch_id),
            lessons=self.lessons,
            prior_failures=self.prior_failures,
            reference=catalog_for(corpus),
            **extra,
        )

    async def discover(self, role: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """The discover_literature tool, charged to this epoch's limits and recorded as requested by ``role``."""
        if self.discovery is None:
            return {"refused": "discovery is not configured in this process"}
        return await run_tool(self.discovery, arguments, agent=role, epoch_id=self.epoch_id)

    # Graph helpers: a graph failure falls back to no graph, never to a failed epoch.

    async def graph_rerank(self, hits: list[Hit]) -> list[Hit]:
        """Reorder store hits by personalized PageRank; the hits and their quotes are unchanged."""
        if self.graph is None or not hits:
            return hits
        try:
            return await asyncio.to_thread(self.graph.rerank, hits)
        except Exception:  # noqa: BLE001
            log.exception("graph rerank failed; keeping search order")
            return hits

    async def pi_graph_hints(self, corpus: str, phenomenon: str) -> list[str]:
        if self.graph is None:
            return []
        try:
            return await asyncio.to_thread(self.graph.pi_hints, corpus, phenomenon)
        except Exception:  # noqa: BLE001
            log.exception("graph hints for the PI failed")
            return []

    async def validator_graph_hints(self, corpus: str, card: MechanismCard) -> list[str]:
        if self.graph is None:
            return []
        try:
            return await self.graph.validator_hints(corpus, card)
        except Exception:  # noqa: BLE001
            log.exception("prior-art lookup for the validator failed")
            return []

    async def _fits(self, role: str, model: str) -> Callable[[str], bool]:
        """A prompt fits if its reservation (input plus expected output) fits what is left of the epoch cap."""
        budget = await self.models.ledger.budget(self.epoch_id)
        left = budget.epoch_usd_cap - budget.epoch_usd_spent - budget.epoch_usd_reserved
        expected = await self.models.expected_output(role, model)
        prices = self.models.ledger.prices

        def fits(prompt: str) -> bool:
            return prices.cost(model, estimate_tokens(prompt), expected) <= left

        return fits

    async def call_json[T: BaseModel](
        self,
        role: str,
        ctx: PromptContext,
        schema: type[T],
        *,
        validate: Callable[[T], None] | None = None,
        prompt: str | None = None,
        model: str | None = None,
        rooms_min: int = 0,
        allow_rooms: bool = True,
        fill: dict[str, Any] | None = None,
    ) -> T:
        """``prompt`` picks the template when several roles share one; ``model`` must be the role's
        tier fallback or the escalation model (the client enforces it).

        With a room broker, the reply schema gains ``open_rooms`` (the open_room action) while the role
        has rooms left; ``rooms_min`` makes that many required, ``allow_rooms=False`` leaves it out. The
        requested rooms are opened and the base ``schema`` object is returned without the field."""
        chosen = model or self.models.routing.agents[role].model
        system, user = messages_within(prompt or role, ctx, await self._fits(role, chosen), self.prompts)
        wrapped = None
        if self.rooms is not None and allow_rooms:
            wrapped = await self.rooms.action_schema(schema, role, self.epoch_id, rooms_min)
        base = wrapped or schema
        target = with_library(base) if self.library is not None else base
        rounds = 0
        while True:
            reply = await self.models.complete_json(self.epoch_id, role, system, user, target, validate=validate,
                                                    model=model, fill=fill)
            actions: LibraryActions | None = getattr(reply, "library_tools", None)
            if self.library is None or actions is None or actions.empty():
                break
            rounds += 1
            text, hits = await self.library.run(actions, ctx.corpus, role=role, trace=self.trace_tool)
            self.admit(hits, ctx)
            user = f"{user}\n\nLibrary results (round {rounds} of {MAX_ROUNDS}):\n{text[:LIBRARY_ROUND_CHARS]}"
            if rounds >= MAX_ROUNDS:
                target = base  # the last call answers without asking for more
        if wrapped is not None:
            await self._open_rooms(role, ctx, getattr(reply, "open_rooms", []))
        return schema.model_validate(reply.model_dump(exclude={"open_rooms", "library_tools"}))

    async def _open_rooms(self, role: str, ctx: PromptContext, actions: list[OpenRoom]) -> None:
        assert self.rooms is not None
        evidence = ctx.scratch.all_hits() if isinstance(ctx.scratch, EvidencePack) else []
        context = f"Opened by {role} during epoch {self.epoch_id} on the phenomenon: {ctx.phenomenon}"
        for action in actions:
            try:
                await self.rooms.open_room(role, action, epoch_id=self.epoch_id, source="epoch",
                                           context=context, evidence=evidence, corpus=ctx.corpus)
            except RoomRefused:
                pass  # recorded by the broker; the epoch reads refusals with the room outcomes
            except Exception:  # noqa: BLE001 - a room must never fail the epoch call that asked for it
                log.exception("%s could not open a room", role)
