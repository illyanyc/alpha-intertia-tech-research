"""Shared dependencies for every agent call."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from research.discovery.service import DiscoveryService
from research.discovery.tool import run_tool
from research.graph.service import GraphService
from research.models import Corpus, Hit, Lesson, MechanismCard
from research.models_client import ModelClient
from research.prompting import PromptContext, PromptLibrary, messages_within
from research.spend import estimate_tokens
from research.store import Store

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

    async def context(self, corpus: Corpus, phenomenon: str, **extra: object) -> PromptContext:
        return PromptContext(
            corpus=corpus,
            namespace=self.store.namespace_name(corpus),
            phenomenon=phenomenon,
            budget=await self.models.ledger.budget(self.epoch_id),
            lessons=self.lessons,
            prior_failures=self.prior_failures,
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
    ) -> T:
        """``prompt`` picks the template when several roles share one; ``model`` must be the role's
        tier fallback or the escalation model (the client enforces it)."""
        chosen = model or self.models.routing.agents[role].model
        system, user = messages_within(prompt or role, ctx, await self._fits(role, chosen), self.prompts)
        return await self.models.complete_json(self.epoch_id, role, system, user, schema, validate=validate,
                                               model=model)
