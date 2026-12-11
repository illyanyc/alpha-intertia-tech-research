"""Turbopuffer store: corpus id -> namespace, idempotent upsert, hybrid search.

Hybrid search runs BM25 (on ``text`` and ``title``) and ANN as two subqueries of one
``multi_query`` call and fuses them here with reciprocal rank fusion. Figure and frame rows
are rescored with the runbook rule (text cosine on the same item and page or timestamp
plus 4 x image cosine) on the small candidate set, after retrieval.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from turbopuffer import NotFoundError

from research.embedder import Embedder
from research.match import (
    MAX_SENTENCES,
    MAX_SENTENCES_PER_HIT,
    HitMatch,
    cosine,
    percent,
    sentence_bounds,
    sentence_spans,
    term_spans,
)
from research.models import (
    TEXT_MODALITIES,
    VISUAL_MODALITIES,
    AddItemsRequest,
    AddItemsResponse,
    Corpus,
    Hit,
    ItemRecord,
    SearchFilters,
    SearchRequest,
    SearchResponse,
    utcnow,
)

log = logging.getLogger("research.store")

CORPUS_NAMESPACES: dict[str, str] = {
    "negative-energy": "negative-energy",
    "quantum": "quantum-compute",
    "energy-grid": "energy-grid",
    "world-models": "world-models",
}
# Empty since the research moved to grid stability and world models (checked 11 Dec 2026: no rows, no Library
# documents, no epoch used them). Kept, not deleted; hidden from the dashboard and from agents' library search.
HIDDEN_CORPORA: frozenset[str] = frozenset({"negative-energy", "quantum"})
MEMORY_NAMESPACE = "agent-memory"

DISTANCE_METRIC = "cosine_distance"
VECTOR_TYPE = "[768]f16"
SCHEMA: dict[str, Any] = {
    "vector": {"type": VECTOR_TYPE, "ann": True},
    "text": {"type": "string", "full_text_search": True},
    "title": {"type": "string", "full_text_search": True},
}
RRF_K = 60
VISUAL_IMAGE_WEIGHT = 4.0
FRAME_WINDOW_S = 30.0
BATCH_TARGET_BYTES = 3_200_000  # Turbopuffer's batch discount reaches 50% near 3.2 MB
# Turbopuffer rejects include_attributes that name a column no row has yet (e.g. video fields before any
# video is ingested), so reads exclude the vector instead of listing columns.
RETURN_ALL_BUT_VECTOR = ["vector"]


class NamespaceLike(Protocol):
    async def write(self, **kwargs: Any) -> Any: ...
    async def query(self, **kwargs: Any) -> Any: ...
    async def multi_query(self, **kwargs: Any) -> Any: ...
    async def hint_cache_warm(self, **kwargs: Any) -> Any: ...


class DocumentSink(Protocol):
    """The document registry, notified of every source written (see ``research.bulk.registry``)."""

    def record_upsert(self, corpus: str, source_key: str, rows: list[dict[str, Any]]) -> None: ...


class NamespaceFactory(Protocol):
    """``AsyncTurbopuffer`` satisfies this: ``client.namespace(name)``."""

    def namespace(self, namespace: str) -> NamespaceLike: ...


class UnknownCorpus(KeyError):
    pass


def _row_dict(row: Any) -> dict[str, Any]:
    if isinstance(row, dict):
        return row
    dumped = row.model_dump() if hasattr(row, "model_dump") else dict(row)
    extra = getattr(row, "model_extra", None) or {}
    return {**dumped, **extra}


def rows_of(result: Any) -> list[dict[str, Any]]:
    rows = result.get("rows") if isinstance(result, dict) else getattr(result, "rows", None)
    return [_row_dict(r) for r in rows or []]


def _results(resp: Any) -> list[Any]:
    return resp.get("results") if isinstance(resp, dict) else resp.results


async def read(ns: NamespaceLike, method: str, **kwargs: Any) -> Any:
    """A namespace that was never written answers 404; for reads that is an empty result."""
    try:
        return await getattr(ns, method)(**kwargs)
    except NotFoundError:
        if method == "multi_query":
            return {"results": [{"rows": []} for _ in kwargs.get("queries", [])]}
        return {"rows": []}


def build_filters(f: SearchFilters) -> Any | None:
    """Translate API filters into a Turbopuffer filter expression."""
    conds: list[Any] = []
    if f.modality:
        conds.append(("modality", "In", list(f.modality)))
    if f.shelf:
        conds.append(("shelf", "In", list(f.shelf)))
    if f.layer:
        conds.append(("layer", "In", list(f.layer)))
    if f.year_min is not None:
        conds.append(("year", "Gte", f.year_min))
    if f.year_max is not None:
        conds.append(("year", "Lte", f.year_max))
    if f.key:
        conds.append(("key", "Eq", f.key))
    if f.video_id:
        conds.append(("video_id", "Eq", f.video_id))
    if f.page_min is not None:
        conds.append(("page", "Gte", f.page_min))
    if f.page_max is not None:
        conds.append(("page", "Lte", f.page_max))
    if f.start_s_min is not None:
        conds.append(("start_s", "Gte", f.start_s_min))
    if f.start_s_max is not None:
        conds.append(("start_s", "Lte", f.start_s_max))
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else ("And", conds)


def rrf(ranked_lists: Iterable[Sequence[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def batch_rows(rows: list[dict[str, Any]], target_bytes: int = BATCH_TARGET_BYTES) -> list[list[dict[str, Any]]]:
    """Group rows into write batches near the discount size, never splitting a row."""
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for row in rows:
        row_bytes = len(json.dumps(row, default=str))
        if current and size + row_bytes > target_bytes:
            batches.append(current)
            current, size = [], 0
        current.append(row)
        size += row_bytes
    if current:
        batches.append(current)
    return batches


def citation_for(attrs: dict[str, Any]) -> str:
    if attrs.get("doi"):
        return f"doi:{attrs['doi']}"
    if attrs.get("url"):
        return str(attrs["url"])
    if attrs.get("video_id"):
        return f"https://www.youtube.com/watch?v={attrs['video_id']}"
    return str(attrs.get("key") or "")


def locator_for(attrs: dict[str, Any]) -> str:
    if attrs.get("page") is not None:
        return f"p. {attrs['page']}"
    if attrs.get("start_s") is not None:
        return f"t={int(float(attrs['start_s']))}s"
    return ""


def _r(x: float | None, digits: int = 4) -> float | None:
    return None if x is None else round(x, digits)


@dataclass(slots=True)
class _Candidate:
    attrs: dict[str, Any]
    rrf: float = 0.0
    cosine: float | None = None  # 1 - cosine distance from the ANN leg
    bm25: float | None = None
    bm25_rank: int | None = None
    vector_rank: int | None = None


class Store:
    def __init__(
        self,
        client: NamespaceFactory,
        embedder: Embedder | None = None,
        *,
        namespace_prefix: str = "",
        registry: DocumentSink | None = None,
        explain_embedder: Any = None,
    ) -> None:
        """``explain_embedder`` embeds sentences for ``SearchRequest.explain`` (a document embedder; the GPU
        endpoint when there is one); without it the query embedder is used if it can embed documents."""
        self._client = client
        self._embedder = embedder
        self._explain_embedder = explain_embedder
        self._prefix = namespace_prefix
        self.registry = registry
        self._upsert_listeners: list[Callable[[AddItemsRequest], Awaitable[None]]] = []

    def add_upsert_listener(self, listener: Callable[[AddItemsRequest], Awaitable[None]]) -> None:
        """Called after each source is written (the citation agent's raw-file manifest)."""
        self._upsert_listeners.append(listener)

    # ------------------------------------------------------------------ namespaces

    def namespace_name(self, corpus: str) -> str:
        try:
            return self._prefix + CORPUS_NAMESPACES[corpus]
        except KeyError as exc:
            raise UnknownCorpus(corpus) from exc

    @property
    def memory_namespace_name(self) -> str:
        return self._prefix + MEMORY_NAMESPACE

    def ns(self, corpus: str) -> NamespaceLike:
        return self._client.namespace(self.namespace_name(corpus))

    def memory_ns(self) -> NamespaceLike:
        return self._client.namespace(self.memory_namespace_name)

    async def warm(self, corpora: Iterable[str] | None = None, *, include_memory: bool = True) -> list[str]:
        """Hint every namespace warm at session start. Returns the names that were hinted."""
        names = [self.namespace_name(c) for c in (corpora or CORPUS_NAMESPACES)]
        targets = [self._client.namespace(n) for n in names]
        if include_memory:
            names.append(self.memory_namespace_name)
            targets.append(self.memory_ns())
        results = await asyncio.gather(*(t.hint_cache_warm() for t in targets), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, NotFoundError):
                raise result
        # A namespace that has never been written does not exist yet; there is nothing to warm.
        return [n for n, r in zip(names, results, strict=True) if not isinstance(r, NotFoundError)]

    # ------------------------------------------------------------------ writes

    async def upsert(self, req: AddItemsRequest) -> AddItemsResponse:
        """Idempotent replace of one source. Ids are the key; stale ids from that source are deleted."""
        ns = self.ns(req.corpus)
        ingested_at = utcnow().isoformat()
        rows: list[dict[str, Any]] = []
        for item in req.rows:
            row = item.model_dump(exclude_none=True)
            row["key"] = req.source_key
            if req.shelf and "shelf" not in row:
                row["shelf"] = req.shelf
            row["ingested_at"] = ingested_at
            if not row.get("authors"):
                row.pop("authors", None)
            rows.append(row)
        batches = batch_rows(rows)
        for batch in batches:
            await ns.write(upsert_rows=batch, distance_metric=DISTANCE_METRIC, schema=SCHEMA)
        ids = [r["id"] for r in rows]
        # After the upserts land, so a crash mid-add leaves old plus new rows and a retry completes.
        await ns.write(delete_by_filter=("And", [("key", "Eq", req.source_key), ("id", "NotIn", ids)]))
        if self.registry is not None:
            await asyncio.to_thread(self.registry.record_upsert, req.corpus, req.source_key, rows)
        for listener in self._upsert_listeners:
            await listener(req)
        return AddItemsResponse(
            corpus=req.corpus, namespace=self.namespace_name(req.corpus), ids=ids, batches=len(batches)
        )

    # ------------------------------------------------------------------ reads

    async def chunks(self, corpus: Corpus, key: str, *, include_vectors: bool = False,
                     limit: int = 1000) -> list[dict[str, Any]]:
        """Every row of one source, in id order (abstract first, then chunks)."""
        kw: dict[str, Any] = {"include_attributes": True} if include_vectors else {"exclude_attributes": ["vector"]}
        resp = await read(self.ns(corpus), "query", filters=("key", "Eq", key), rank_by=("id", "asc"),
                          top_k=limit, **kw)
        return rows_of(resp)

    async def has_rows(self, corpus: Corpus) -> bool:
        resp = await read(self.ns(corpus), "query", rank_by=("id", "asc"), top_k=1, include_attributes=["id"])
        return bool(rows_of(resp))

    async def get(self, corpus: Corpus, item_id: str) -> ItemRecord | None:
        resp = await read(
            self.ns(corpus), "query", filters=("id", "Eq", item_id), rank_by=("id", "asc"), top_k=1,
            include_attributes=True,
        )
        rows = rows_of(resp)
        if not rows:
            return None
        attrs = {k: v for k, v in rows[0].items() if k not in {"vector", "$dist"}}
        return ItemRecord(id=str(attrs.pop("id")), corpus=corpus, attributes=attrs)

    async def search(self, req: SearchRequest, *, lexical_only: bool = False) -> SearchResponse:
        started = time.perf_counter()
        ns = self.ns(req.corpus)
        flt = build_filters(req.filters)
        fetch = max(req.k * 3, 30)
        vector = await self._embedder.embed_query(req.query) if self._embedder and not lexical_only else None

        def sub(rank_by: Any) -> dict[str, Any]:
            q: dict[str, Any] = {"rank_by": rank_by, "top_k": fetch, "exclude_attributes": RETURN_ALL_BUT_VECTOR}
            if flt is not None:
                q["filters"] = flt
            return q

        queries = [sub(("Sum", (("text", "BM25", req.query), ("title", "BM25", req.query))))]
        if vector is not None:
            queries.append(sub(("vector", "ANN", vector)))
        resp = await read(ns, "multi_query", queries=queries)
        results = _results(resp)
        bm25_rows = rows_of(results[0])
        ann_rows = rows_of(results[1]) if vector is not None else []

        cands: dict[str, _Candidate] = {}
        for row in bm25_rows + ann_rows:
            cands.setdefault(str(row["id"]), _Candidate(attrs=row))
        for rank, row in enumerate(ann_rows, start=1):
            cand = cands[str(row["id"])]
            cand.vector_rank = rank
            if row.get("$dist") is not None:
                cand.cosine = 1.0 - float(row["$dist"])
        for rank, row in enumerate(bm25_rows, start=1):
            cand = cands[str(row["id"])]
            cand.bm25_rank = rank
            if row.get("$dist") is not None:
                cand.bm25 = float(row["$dist"])
        fused = rrf([[str(r["id"]) for r in bm25_rows], [str(r["id"]) for r in ann_rows]])
        for doc_id, score in fused.items():
            cands[doc_id].rrf = score

        visual_scores: dict[str, float] = {}
        if req.visual and vector is not None:
            visual_scores = await self._visual_scores(ns, vector, cands)

        def order(item: tuple[str, _Candidate]) -> tuple[int, float]:
            doc_id, cand = item
            if doc_id in visual_scores:
                return (0, -visual_scores[doc_id])
            return (1, -cand.rrf)

        ranked = sorted(cands.items(), key=order)[: req.k]
        hits = [self._hit(req.corpus, doc_id, c, visual_scores.get(doc_id, c.rrf)) for doc_id, c in ranked]
        for hit, (doc_id, c) in zip(hits, ranked, strict=True):
            hit.match = HitMatch(cosine=_r(c.cosine), bm25=_r(c.bm25), bm25_rank=c.bm25_rank, vector_rank=c.vector_rank,
                                 fused=round(c.rrf, 6), visual=_r(visual_scores.get(doc_id)), percent=percent(c.cosine),
                                 terms=term_spans(hit.quote, req.query))
        if req.explain and vector is not None:
            await self._explain(hits, vector)
        return SearchResponse(
            corpus=req.corpus,
            namespace=self.namespace_name(req.corpus),
            hits=hits,
            vector_leg=vector is not None,
            took_ms=(time.perf_counter() - started) * 1000,
        )

    async def _explain(self, hits: list[Hit], query_vector: list[float]) -> None:
        """Cosine of each sentence of the returned hits to the query, in one batched embedding call."""
        embedder = self._explain_embedder or self._embedder
        if not hasattr(embedder, "embed_documents"):
            return
        plan: list[tuple[Hit, list[tuple[int, int]]]] = []
        texts: list[str] = []
        for hit in hits:
            if hit.match is None or hit.modality not in TEXT_MODALITIES:
                continue
            bounds = sentence_bounds(hit.quote)[:MAX_SENTENCES_PER_HIT]
            bounds = bounds[: max(0, MAX_SENTENCES - len(texts))]
            if bounds:
                plan.append((hit, bounds))
                texts += [hit.quote[s:e] for s, e in bounds]
        if not texts:
            return
        try:
            vectors = await embedder.embed_documents(texts)  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001 - the explanation is optional; the search result stands without it
            log.warning("sentence similarity failed; returning hits without it", exc_info=True)
            return
        it = iter(vectors)
        for hit, bounds in plan:
            sims = [cosine(next(it), query_vector) for _ in bounds]
            assert hit.match is not None
            hit.match.sentences = sentence_spans(bounds, sims)

    async def _visual_scores(
        self, ns: NamespaceLike, vector: list[float], cands: dict[str, _Candidate]
    ) -> dict[str, float]:
        """text cosine on the same item and page (or timestamp window) + 4 x image cosine."""
        visual = {i: c for i, c in cands.items() if c.attrs.get("modality") in VISUAL_MODALITIES}
        if not visual:
            return {}
        keys = sorted({str(c.attrs["key"]) for c in visual.values() if c.attrs.get("key")})
        videos = sorted({str(c.attrs["video_id"]) for c in visual.values() if c.attrs.get("video_id")})
        scope: list[Any] = []
        if keys:
            scope.append(("key", "In", keys))
        if videos:
            scope.append(("video_id", "In", videos))
        text_rows: list[dict[str, Any]] = []
        if scope:
            resp = await read(
                ns, "query", rank_by=("vector", "ANN", vector),
                top_k=200,
                filters=("And", [("modality", "In", sorted(TEXT_MODALITIES)), ("Or", scope)]),
                exclude_attributes=RETURN_ALL_BUT_VECTOR,
            )
            text_rows = rows_of(resp)

        def text_cos(attrs: dict[str, Any]) -> float:
            best = 0.0
            for row in text_rows:
                if row.get("$dist") is None:
                    continue
                same_page = (
                    attrs.get("key") is not None
                    and row.get("key") == attrs.get("key")
                    and row.get("page") == attrs.get("page")
                )
                same_time = (
                    attrs.get("video_id") is not None
                    and row.get("video_id") == attrs.get("video_id")
                    and row.get("start_s") is not None
                    and attrs.get("start_s") is not None
                    and abs(float(row["start_s"]) - float(attrs["start_s"])) < FRAME_WINDOW_S
                )
                if same_page or same_time:
                    best = max(best, 1.0 - float(row["$dist"]))
            return best

        return {
            doc_id: text_cos(c.attrs) + VISUAL_IMAGE_WEIGHT * (c.cosine or 0.0)
            for doc_id, c in visual.items()
        }

    @staticmethod
    def _hit(corpus: Corpus, doc_id: str, cand: _Candidate, score: float) -> Hit:
        a = cand.attrs
        return Hit(
            id=doc_id,
            corpus=corpus,
            modality=a.get("modality", "chunk"),
            score=float(score),
            title=str(a.get("title") or ""),
            year=a.get("year"),
            citation=citation_for(a),
            locator=locator_for(a),
            quote=str(a.get("text") or "")[:800],
        )
