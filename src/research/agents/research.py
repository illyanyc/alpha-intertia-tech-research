"""Research agent: search one namespace, label hits, return an EvidencePack.

Two model calls with the store in between. The model first proposes search wording (bounded),
the runner runs three searches per query in parallel (text, figures, video), then the model
labels the returned hit ids. The pack is built from stored hits, so every quote is copied
from the store and the model cannot invent one.
"""

from __future__ import annotations

import asyncio

from pydantic import BaseModel, Field

from research.agents.base import AgentDeps
from research.models import Corpus, EvidencePack, Hit, SearchFilters, SearchRequest

MODALITY_GROUPS: tuple[tuple[list[str], bool], ...] = (
    (["chunk", "abstract"], False),
    (["figure"], True),
    (["transcript", "frame"], True),
)
PER_SEARCH_K = 8
MAX_STORE_CONCURRENCY = 8  # an unpinned namespace allows 16 concurrent queries


class ResearchQueries(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=6)


class ResearchLabels(BaseModel):
    support: list[str] = Field(default_factory=list)
    contradict: list[str] = Field(default_factory=list)
    context: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


PLAN_TASK = (
    "Step 1 of 2. Before you see any hits, return JSON {{\"queries\": [...]}} with 1 to {n} short search "
    "strings for this namespace: names, phrases, and paraphrases. Do not answer the question."
)
LABEL_TASK = (
    "Step 2 of 2. These are the hits the store returned, one JSON object per line. Label them. "
    "Return JSON {\"support\": [ids], \"contradict\": [ids], \"context\": [ids], \"gaps\": [strings]}. "
    "Use only ids from this list. An id appears in at most one list. Leave out hits that are irrelevant. "
    "A gap is something you searched for and did not find.\n\n"
)


async def gather_hits(deps: AgentDeps, corpus: Corpus, queries: list[str]) -> list[Hit]:
    sem = asyncio.Semaphore(MAX_STORE_CONCURRENCY)

    async def one(query: str, modalities: list[str], visual: bool) -> list[Hit]:
        async with sem:
            resp = await deps.store.search(SearchRequest(
                corpus=corpus, query=query, k=PER_SEARCH_K, visual=visual,
                filters=SearchFilters(modality=modalities),
            ))
            return resp.hits

    batches = await asyncio.gather(*(one(q, m, v) for q in queries for m, v in MODALITY_GROUPS))
    best: dict[str, Hit] = {}
    for hit in (h for batch in batches for h in batch):
        if hit.id not in best or hit.score > best[hit.id].score:
            best[hit.id] = hit
    return sorted(best.values(), key=lambda h: -h.score)


def build_pack(corpus: Corpus, phenomenon: str, hits: list[Hit], labels: ResearchLabels) -> EvidencePack:
    by_id = {h.id: h for h in hits}
    seen: set[str] = set()

    def pick(ids: list[str]) -> list[Hit]:
        out = []
        for i in ids:
            if i in by_id and i not in seen:
                seen.add(i)
                out.append(by_id[i])
        return out

    return EvidencePack(
        corpus=corpus, phenomenon=phenomenon,
        support=pick(labels.support), contradict=pick(labels.contradict), context=pick(labels.context),
        gaps=list(labels.gaps) + ([] if hits else ["the store returned no hits for any query"]),
    )


async def run_research(deps: AgentDeps, corpus: Corpus, phenomenon: str, *, model: str | None = None) -> EvidencePack:
    """``model`` reruns the whole search on the undergrad tier's fallback (quote-match failure)."""
    max_queries = deps.models.routing.retry("research_queries", 3)
    plan_ctx = await deps.context(corpus, phenomenon, task=PLAN_TASK.format(n=max_queries))
    plan = await deps.call_json("research", plan_ctx, ResearchQueries, model=model)
    queries = [q.strip() for q in plan.queries if q.strip()][:max_queries] or [phenomenon[:500]]

    hits = await deps.graph_rerank(await gather_hits(deps, corpus, queries))
    if not hits:
        return build_pack(corpus, phenomenon, [], ResearchLabels(gaps=[f"no hits for: {q}" for q in queries]))

    listing = "\n".join(h.model_dump_json() for h in hits)
    known = {h.id for h in hits}

    def validate(labels: ResearchLabels) -> None:
        unknown = [i for i in labels.support + labels.contradict + labels.context if i not in known]
        if unknown:
            raise ValueError(f"ids not in the store results: {unknown[:5]}")

    label_ctx = await deps.context(corpus, phenomenon, task=LABEL_TASK + listing)
    labels = await deps.call_json("research", label_ctx, ResearchLabels, validate=validate, model=model)
    return build_pack(corpus, phenomenon, hits, labels)
