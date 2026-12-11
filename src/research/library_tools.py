"""Library tools for every agent: ``search`` across every paper namespace and ``read_paper`` for full text.

Agents reply in JSON, so the tools are an action field on the reply (like ``open_rooms``): a reply may ask
for searches and reads; the runner executes them, appends the results to the prompt and calls the agent
again, a bounded number of rounds. Every hit an agent was shown joins the epoch's evidence pack, so the
quote check, the solver's id check and the citations gate treat a cross-namespace source like any other.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from research.bulk.registry import DocRegistry
from research.models import Corpus, Hit, SearchFilters, SearchRequest
from research.spend import estimate_tokens
from research.store import CORPUS_NAMESPACES, HIDDEN_CORPORA, Store, citation_for, locator_for

SEARCH_K = 8
MAX_SEARCH_K = 20
READ_PART_TOKENS = 6000  # one read returns at most this much text; the agent asks for the next part
MAX_ROUNDS = 2  # tool rounds per agent call, on top of the call itself
CHUNK_ROWS = 1000

Trace = Callable[[str, dict[str, Any]], Awaitable[None]]


class SearchCall(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    corpora: list[Corpus] | None = Field(
        default=None, description="Namespaces to search; omit for every paper namespace (this topic's first).")
    rank: Literal["own_first", "merged"] = Field(
        default="own_first", description="own_first: this topic's hits, then the others'; merged: one list by score.")
    k: int = Field(default=SEARCH_K, ge=1, le=MAX_SEARCH_K, description="Hits per namespace.")


class ReadCall(BaseModel):
    id: str = Field(min_length=3, max_length=300, description="A paper id or any hit id from it (key#n).")
    part: int = Field(default=0, ge=0, description="Which part of a long paper, from 0.")


class LibraryActions(BaseModel):
    """Ask for more of the library before you answer. Results come back in the next turn, and every hit
    you are shown may be cited like the evidence pack. Leave empty when you have what you need."""

    searches: list[SearchCall] = Field(default_factory=list, max_length=4)
    reads: list[ReadCall] = Field(default_factory=list, max_length=3)

    def empty(self) -> bool:
        return not self.searches and not self.reads


class Paper(BaseModel):
    id: str
    corpus: str
    title: str = ""
    year: int | None = None
    doi: str | None = None
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    kind: Literal["full_text", "abstract_only"]
    has_raw_file: bool = False
    part: int = 0
    parts: int = 1
    text: str = ""  # "[chunk id] text" lines for full text; the abstract otherwise


def source_key(hit_or_paper_id: str) -> str:
    return hit_or_paper_id.split("#", 1)[0]


class Library:
    def __init__(self, store: Store, registry: DocRegistry | None = None) -> None:
        self.store = store
        self.registry = registry if registry is not None else getattr(store, "registry", None)

    def corpora(self, own: str | None) -> list[str]:
        """Every paper namespace, this topic's first. A namespace added to the store is included automatically."""
        names = [c for c in CORPUS_NAMESPACES if c not in HIDDEN_CORPORA]
        return sorted(names, key=lambda c: (c != own, c))

    async def search(self, call: SearchCall, own: str | None) -> list[Hit]:
        targets = [c for c in (call.corpora or self.corpora(own)) if c in CORPUS_NAMESPACES]
        targets = sorted(targets, key=lambda c: (c != own, c))

        async def one(corpus: str) -> list[Hit]:
            resp = await self.store.search(SearchRequest(corpus=corpus, query=call.query, k=call.k,  # type: ignore[arg-type]
                                                         filters=SearchFilters(modality=["chunk", "abstract"])))
            return resp.hits

        batches = await asyncio.gather(*(one(c) for c in targets))
        if call.rank == "merged":
            return sorted((h for b in batches for h in b), key=lambda h: -h.score)
        return [h for b in batches for h in b]

    async def read(self, call: ReadCall) -> tuple[Paper | None, list[Hit]]:
        """The stored text of one paper, in parts of at most READ_PART_TOKENS, and the hits for that part."""
        key = source_key(call.id)
        doc = self.registry.get(None, key) if self.registry is not None else None
        corpora = [doc.corpus] if doc else self.corpora(None)
        rows: list[dict[str, Any]] = []
        corpus = None
        for c in corpora:
            rows = await self.store.chunks(c, key, limit=CHUNK_ROWS)  # type: ignore[arg-type]
            if rows:
                corpus = c
                break
        if doc is None and not rows:
            return None, []
        corpus = corpus or (doc.corpus if doc else "")
        first = rows[0] if rows else {}
        meta = dict(
            id=key, corpus=corpus, title=(doc.title if doc else None) or str(first.get("title") or ""),
            year=(doc.year if doc else None) or first.get("year"), doi=(doc.doi if doc else None) or first.get("doi"),
            authors=(doc.authors if doc else None) or list(first.get("authors") or []),
            venue=doc.venue if doc else None, has_raw_file=bool(doc and doc.raw) or bool(first.get("file")),
        )
        chunks = sorted((r for r in rows if r.get("modality") == "chunk"), key=lambda r: _chunk_no(str(r["id"])))
        if not chunks:
            abstract = next((r for r in rows if r.get("modality") == "abstract"), None)
            text = (doc.abstract if doc and doc.abstract else None) or str((abstract or {}).get("text") or "")
            hits = [_row_hit(corpus, abstract)] if abstract else []
            return Paper(kind="abstract_only", text=text, **meta), hits
        parts = _parts(chunks)
        part = min(call.part, len(parts) - 1)
        lines = [f"[{r['id']}] {r.get('text') or ''}" for r in parts[part]]
        return (Paper(kind="full_text", part=part, parts=len(parts), text="\n".join(lines), **meta),
                [_row_hit(corpus, r) for r in parts[part]])

    async def run(self, actions: LibraryActions, own: str | None, *, role: str,
                  trace: Trace | None = None) -> tuple[str, list[Hit]]:
        """Execute one round of actions; returns the text for the agent and every hit it was shown."""
        out: list[str] = []
        shown: list[Hit] = []
        for call in actions.searches:
            try:
                hits = await self.search(call, own)
            except Exception as exc:  # noqa: BLE001 - a failed search is reported to the agent, not raised
                out.append(f"search {call.query!r} failed: {type(exc).__name__}")
                continue
            shown += hits
            out.append(f"search {call.query!r} ({', '.join(call.corpora or self.corpora(own))}): {len(hits)} hit(s)\n"
                       + "\n".join(h.model_dump_json(include={"id", "corpus", "title", "year", "citation", "locator",
                                                             "quote"}) for h in hits))
            if trace is not None:
                await trace("search", {"role": role, "query": call.query, "corpora": call.corpora, "rank": call.rank,
                                       "hits": [trace_hit(h) for h in hits]})
        for call in actions.reads:
            try:
                paper, hits = await self.read(call)
            except Exception as exc:  # noqa: BLE001
                out.append(f"read {call.id!r} failed: {type(exc).__name__}")
                continue
            if paper is None:
                out.append(f"read {call.id!r}: no such paper in any namespace")
                continue
            shown += hits
            more = (f' Read again with "part": {paper.part + 1} for the next part.'
                    if paper.part + 1 < paper.parts else "")
            head = f"read {paper.id} ({paper.corpus}, {paper.kind}, part {paper.part + 1} of {paper.parts}).{more}"
            out.append(head + "\n" + json.dumps(paper.model_dump(exclude={"text"})) + "\n" + paper.text)
            if trace is not None:
                await trace("read", {"role": role, "id": paper.id, "corpus": paper.corpus, "kind": paper.kind,
                                     "part": paper.part, "parts": paper.parts, "hits": [h.id for h in hits]})
        return "\n\n".join(out), shown


def trace_hit(h: Hit) -> dict[str, Any]:
    """A search hit for the epoch trace: why it was retrieved (scores and the query terms it matched)."""
    out: dict[str, Any] = {"id": h.id, "corpus": h.corpus, "score": h.score}
    if h.match is not None:
        out |= h.match.model_dump(include={"cosine", "bm25", "bm25_rank", "vector_rank", "fused", "visual", "percent"})
        out["terms"] = sorted({s.term for s in h.match.terms if s.term})
    return out


def _chunk_no(row_id: str) -> int:
    tail = row_id.rsplit("#", 1)[-1]
    return int(tail) if tail.isdigit() else -1


def _parts(chunks: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    parts: list[list[dict[str, Any]]] = [[]]
    used = 0
    for r in chunks:
        n = estimate_tokens(str(r.get("text") or "")) + 8
        if parts[-1] and used + n > READ_PART_TOKENS:
            parts.append([])
            used = 0
        parts[-1].append(r)
        used += n
    return parts


def _row_hit(corpus: str, row: dict[str, Any]) -> Hit:
    return Hit(id=str(row["id"]), corpus=corpus, modality=row.get("modality", "chunk"), score=0.0,  # type: ignore[arg-type]
               title=str(row.get("title") or ""), year=row.get("year"), citation=citation_for(row),
               locator=locator_for(row), quote=str(row.get("text") or "")[:800])
