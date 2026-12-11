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
from research.refdata import PackSource, named_sources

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
    # Literature the store lacks, for the discovery service to fetch (free sources, under its own caps).
    discover: list[str] = Field(default_factory=list, max_length=6)


DISCOVER_LIMIT = 2  # discovery calls per research step; the service allows 3 per epoch and 200 new docs a day


PLAN_TASK = (
    "Step 1 of 2. Before you see any hits, return JSON {{\"queries\": [...]}} with 1 to {n} short search "
    "strings for this namespace: names, phrases, and paraphrases. Do not answer the question."
)
AGENDA_TASK = "\n\nThe PI's question for this epoch (search for what it needs):\n{agenda}"
LABEL_TASK = (
    "Step 2 of 2. These are the hits the store returned, one JSON object per line. Label them. "
    "Return JSON {\"support\": [ids], \"contradict\": [ids], \"context\": [ids], \"gaps\": [strings]}. "
    "Use only ids from this list. An id appears in at most one list. Leave out hits that are irrelevant. "
    "A gap is something you searched for and did not find. When you report gaps, you may also return "
    "\"discover\": up to 2 short search strings for published literature that would fill them; the runner "
    "fetches open-access papers for them and shows you the hits once more.\n\n"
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


CARD_ROWS = 20  # a data card is a few chunks; fetch all of them


async def named_card_hits(deps: AgentDeps, corpus: Corpus, named: list[PackSource]) -> list[Hit]:
    """Every row of each named data card (a key-filtered search), so the card lands whole: epoch
    20261210T180932Z-6515ea had four of the Kundur card's five chunks and missed the one with its loads."""
    out: list[Hit] = []
    for src in named:
        resp = await deps.store.search(SearchRequest(corpus=corpus, query=src.title, k=CARD_ROWS,
                                                     filters=SearchFilters(key=src.key)))
        out += [h for h in resp.hits if h.id.split("#", 1)[0] == src.key]
    return out


def merge_hits(hits: list[Hit], extra: list[Hit]) -> list[Hit]:
    seen = {h.id for h in hits}
    return [*hits, *(h for h in extra if h.id not in seen and not seen.add(h.id))]


def with_named(hits: list[Hit], labels: ResearchLabels, named: list[PackSource]) -> ResearchLabels:
    """Every named case or dataset lands in the pack whole: each of its chunks the labels left out goes to
    context, and a named source the store did not return becomes a gap."""
    placed = set(labels.support + labels.contradict + labels.context)
    context, gaps = list(labels.context), list(labels.gaps)
    for src in named:
        own = [h for h in hits if h.id.split("#", 1)[0] == src.key]
        if not own:
            gaps.append(f"named source {src.key} ({src.title}) returned no hits")
        context += [h.id for h in own if h.id not in placed and h.id not in context]
    return labels.model_copy(update={"context": context, "gaps": gaps})


def discovery_queries(labels: ResearchLabels) -> list[str]:
    """The labels' discovery requests, only alongside a reported gap: whitespace folded, 3 to 300 characters,
    deduplicated case-insensitively, at most ``DISCOVER_LIMIT``."""
    if not labels.gaps:
        return []
    out: list[str] = []
    for raw in labels.discover:
        query = " ".join(raw.split())[:300]
        if len(query) >= 3 and query.casefold() not in {q.casefold() for q in out}:
            out.append(query)
    return out[:DISCOVER_LIMIT]


async def discover_gaps(deps: AgentDeps, corpus: Corpus, queries: list[str]) -> tuple[int, list[str]]:
    """Run the discovery service for each query; (documents added, notes for the pack's gaps)."""
    added, notes = 0, []
    for query in queries:
        result = await deps.discover("research", {"corpus": corpus, "query": query, "max_results": 10})
        if "refused" in result or "error" in result:
            notes.append(f"discovery for '{query}' did not run: {result.get('refused') or result.get('error')}")
            break  # a cap or an unconfigured service refuses every later call too
        n = len(result.get("added") or [])
        added += n
        notes.append(f"discovery for '{query}' added {n} document(s)")
    return added, notes


def build_pack(corpus: Corpus, phenomenon: str, hits: list[Hit], labels: ResearchLabels) -> EvidencePack:
    by_id = {h.id: h.model_copy(update={"match": None}) for h in hits}  # the pack keeps the evidence, not the scores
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


async def run_research(deps: AgentDeps, corpus: Corpus, phenomenon: str, *, model: str | None = None,
                       agenda: str | None = None) -> EvidencePack:
    """``model`` reruns the whole search on the undergrad tier's fallback (quote-match failure).

    ``agenda`` is the PI's question. Cases and datasets it (or the phenomenon) names from the corpus's
    reference pack, such as the Kundur two-area or IEEE 39-bus cards, are searched by title on top of the
    model's queries and always land in the pack (``with_named``)."""
    max_queries = deps.models.routing.retry("research_queries", 3)
    task = PLAN_TASK.format(n=max_queries) + (AGENDA_TASK.format(agenda=agenda) if agenda else "")
    plan_ctx = await deps.context(corpus, phenomenon, task=task)
    plan = await deps.call_json("research", plan_ctx, ResearchQueries, model=model)
    queries = [q.strip() for q in plan.queries if q.strip()][:max_queries] or [phenomenon[:500]]
    named = named_sources(corpus, f"{phenomenon}\n{agenda or ''}")
    queries += [src.title for src in named if src.title not in queries]

    hits = await deps.graph_rerank(await gather_hits(deps, corpus, queries))
    hits = merge_hits(hits, await named_card_hits(deps, corpus, named))
    if not hits:
        return build_pack(corpus, phenomenon, [],
                          with_named([], ResearchLabels(gaps=[f"no hits for: {q}" for q in queries]), named))

    listing = "\n".join(h.model_dump_json(exclude={"match"}) for h in hits)
    known = {h.id for h in hits}

    def validate(labels: ResearchLabels) -> None:
        """Mostly-invented labels go back for repair; a few stray ids are dropped with a gap note (epoch
        20261211T215131Z-d07dd1 errored after three replies that each named a handful of unlisted chunks)."""
        placed = labels.support + labels.contradict + labels.context
        unknown = [i for i in placed if i not in known]
        if not unknown:
            return
        if len(unknown) * 2 > len(placed):
            raise ValueError(f"ids not in the store results: {unknown[:5]}")
        for field in ("support", "contradict", "context"):
            setattr(labels, field, [i for i in getattr(labels, field) if i in known])
        labels.gaps.append(f"dropped {len(unknown)} labeled id(s) the store did not return: {unknown[:5]}")

    label_ctx = await deps.context(corpus, phenomenon, task=LABEL_TASK + listing)
    labels = await deps.call_json("research", label_ctx, ResearchLabels, validate=validate, model=model)
    if wanted := discovery_queries(labels):
        added, notes = await discover_gaps(deps, corpus, wanted)
        fresh = [h for h in await gather_hits(deps, corpus, wanted) if h.id not in known] if added else []
        if fresh:
            hits = merge_hits(hits, fresh)
            known |= {h.id for h in fresh}
            listing = "\n".join(h.model_dump_json(exclude={"match"}) for h in hits)
            label_ctx = await deps.context(corpus, phenomenon, task=LABEL_TASK + listing)
            labels = await deps.call_json("research", label_ctx, ResearchLabels, validate=validate, model=model)
        labels = labels.model_copy(update={"gaps": [*labels.gaps, *notes]})
    return build_pack(corpus, phenomenon, hits, with_named(hits, labels, named))
