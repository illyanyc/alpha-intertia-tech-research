"""Discovery pipeline: search free sources, merge, dedupe against the store, admit, fetch, embed, upsert.

Limits, in order, before any request leaves the process:

1. The spend caps must be confirmed, and today's, this month's, and (for an agent call) this epoch's
   model spend must still be under their caps. Discovery itself spends no model dollars.
2. Calls per epoch, calls per day, and new documents per day from ``config/discovery.toml``.
3. OpenAlex is dropped for the rest of the day once its free allowance is near.

One discovery runs at a time per process. Every row carries its provenance: source, url, license,
fetched_at, requested_by, and the discovery run id.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Any

from turbopuffer import BadRequestError

from research.discovery import sources as src
from research.discovery.admission import admit
from research.discovery.fulltext import chunk_pages, fetch_pdf
from research.discovery.log import DiscoveryLog
from research.discovery.models import (
    ALL_SOURCES,
    AddedDoc,
    Candidate,
    DiscoverRequest,
    DiscoverResult,
    DiscoveryConfig,
    SkippedDoc,
)
from research.embedder import DocumentEmbedder
from research.models import AddItemsRequest, ItemRow, utcnow
from research.spend import SpendError, SpendLedger
from research.store import Store, read, rows_of

GLOB_SPECIAL = str.maketrans({"*": "\\*", "?": "\\?", "[": "\\[", "]": "\\]"})


class DiscoveryRefused(RuntimeError):
    """A limit or a cap stops this call before any request is sent."""


@dataclass(slots=True)
class _Merged:
    cand: Candidate
    seen_in: list[str] = field(default_factory=list)


def _fill(into: Candidate, other: Candidate) -> None:
    if len(other.abstract) > len(into.abstract):
        into.abstract = other.abstract
    for name in ("doi", "arxiv_id", "year", "url", "license"):
        if getattr(into, name) is None and getattr(other, name) is not None:
            setattr(into, name, getattr(other, name))
    if other.pdf_url and (into.pdf_url is None or (other.license and not into.license)):
        into.pdf_url = other.pdf_url
    if len(other.authors) > len(into.authors):
        into.authors = other.authors
    if other.cited_by is not None:
        into.cited_by = max(into.cited_by or 0, other.cited_by)


def _identity(c: Candidate) -> list[str]:
    keys = [f"title:{c.title_key}"] if c.title_key else []
    if c.arxiv_id:
        keys.append(f"arxiv:{c.arxiv_id}")
    if c.doi:
        keys.append(f"doi:{c.doi}")
    return keys


def merge(per_source: list[list[Candidate]]) -> list[_Merged]:
    """Interleave sources by rank, and fold candidates that share an arXiv id, DOI, or folded title."""
    merged: list[_Merged] = []
    index: dict[str, _Merged] = {}
    depth = max((len(lst) for lst in per_source), default=0)
    for rank in range(depth):
        for lst in per_source:
            if rank >= len(lst):
                continue
            c = lst[rank]
            group = next((index[k] for k in _identity(c) if k in index), None)
            if group is None:
                group = _Merged(cand=c.model_copy(deep=True))
                merged.append(group)
            else:
                _fill(group.cand, c)
            if c.source not in group.seen_in:
                group.seen_in.append(c.source)
            for k in _identity(c) + _identity(group.cand):
                index.setdefault(k, group)
    return merged


@dataclass
class DiscoveryService:
    store: Store
    embedder: DocumentEmbedder | None
    http: src.Http
    log: DiscoveryLog
    config: DiscoveryConfig
    ledger: SpendLedger | None = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def close(self) -> None:
        await self.log.close()

    # ------------------------------------------------------------------ limits

    async def _check_limits(self, req: DiscoverRequest, epoch_id: str | None) -> None:
        lim = self.config.limits
        if req.corpus not in self.config.admission:
            raise DiscoveryRefused(f"no admission rule for corpus {req.corpus!r} in config/discovery.toml")
        if not req.dry_run and self.embedder is None:
            raise DiscoveryRefused("no document embedder configured (EMBEDDER_URL)")
        if self.ledger is not None:
            try:
                self.ledger.check_confirmed()
            except SpendError as exc:
                raise DiscoveryRefused(str(exc)) from exc
            caps, totals = self.ledger.caps, await self.ledger.totals()
            if totals["day_usd"] >= caps.day_usd or totals["month_usd"] >= caps.month_usd:
                raise DiscoveryRefused("the day or month spend cap is already reached")
            if epoch_id is not None:
                b = await self.ledger.budget(epoch_id)
                if b.epoch_usd_spent + b.epoch_usd_reserved >= b.epoch_usd_cap:
                    raise DiscoveryRefused("this epoch's spend cap is already reached")
        if epoch_id is not None and await self.log.calls_for_epoch(epoch_id) >= lim.calls_per_epoch:
            raise DiscoveryRefused(f"{lim.calls_per_epoch} discovery calls already made in this epoch")
        if not req.dry_run:
            if await self.log.calls_today() >= lim.calls_per_day:
                raise DiscoveryRefused(f"{lim.calls_per_day} discovery calls already made today")
            if await self.log.docs_today() >= lim.new_docs_per_day:
                raise DiscoveryRefused(f"{lim.new_docs_per_day} new documents already added today")

    # ------------------------------------------------------------------ pipeline

    async def discover(self, req: DiscoverRequest, *, requested_by: str, epoch_id: str | None = None) -> DiscoverResult:
        async with self._lock:
            await self._check_limits(req, epoch_id)
            run_id = uuid.uuid4().hex[:16]
            await self.log.start(run_id, req.corpus, req.query, requested_by, epoch_id, req.dry_run)
            result = DiscoverResult(run_id=run_id, corpus=req.corpus, namespace=self.store.namespace_name(req.corpus),
                                    query=req.query, requested_by=requested_by, dry_run=req.dry_run)
            try:
                await self._run(req, result)
            except Exception as exc:
                await self.log.finish(run_id, "error", result, f"{type(exc).__name__}: {exc}")
                raise
            await self.log.finish(run_id, "ok", result, "; ".join(f"{k}: {v}" for k, v in result.source_errors.items()))
            return result

    async def _search(self, req: DiscoverRequest, result: DiscoverResult) -> list[list[Candidate]]:
        lim = self.config.limits
        n = min(req.max_results, lim.max_results_per_call)
        wanted = list(req.sources or ALL_SOURCES)
        if "openalex" in wanted and await self.log.openalex_usd_today() >= lim.openalex_usd_per_day:
            wanted.remove("openalex")
            result.source_errors["openalex"] = "skipped: today's free OpenAlex allowance is used"

        async def one(name: str) -> list[Candidate]:
            match name:
                case "arxiv":
                    return await src.search_arxiv(self.http, req.query, n)
                case "openalex":
                    found, cost = await src.search_openalex(self.http, req.query, n)
                    await self.log.add_openalex_cost(result.run_id, cost)
                    return found
                case "semantic_scholar":
                    return await src.search_semantic_scholar(self.http, req.query, n)
                case "core":
                    return await src.search_core(self.http, req.query, n)
                case _:
                    raise src.SourceError(f"unknown source {name!r}")

        outcomes = await asyncio.gather(*(one(s) for s in wanted), return_exceptions=True)
        found: list[list[Candidate]] = []
        for name, out in zip(wanted, outcomes, strict=True):
            if isinstance(out, src.SourceError):
                result.source_errors[name] = str(out)
            elif isinstance(out, BaseException):
                raise out
            else:
                found.append(out)
        return found

    async def exists(self, corpus: str, c: Candidate) -> bool:
        """Already in the namespace under this key, DOI (any case), arXiv id, or content hash."""
        key_only: Any = ("key", "Eq", c.source_key)
        conds: list[Any] = [key_only, ("content_hash", "Eq", c.content_hash)]
        if c.doi:
            conds.append(("doi", "IGlob", c.doi.translate(GLOB_SPECIAL)))
        if c.arxiv_id:
            conds.append(("arxiv_id", "Eq", c.arxiv_id))
        ns = self.store.ns(corpus)
        q = {"rank_by": ("id", "asc"), "top_k": 1, "include_attributes": ["id"]}
        try:
            resp = await read(ns, "query", filters=("Or", conds), **q)
        except BadRequestError:
            # An attribute this namespace has never stored can be rejected in a filter; the key always exists.
            resp = await read(ns, "query", filters=key_only, **q)
        return bool(rows_of(resp))

    async def _run(self, req: DiscoverRequest, result: DiscoverResult) -> None:
        lim = self.config.limits
        rule = self.config.admission[req.corpus]
        merged = merge(await self._search(req, result))[: min(req.max_results, lim.max_results_per_call)]
        room = min(lim.max_new_docs_per_call, lim.new_docs_per_day - await self.log.docs_today())
        for group in merged:
            c = group.cand
            verdict = admit(c, rule)
            if not verdict.admitted:
                result.skipped.append(SkippedDoc(title=c.title, source_key=c.source_key, reason=verdict.reason))
                continue
            if await self.exists(req.corpus, c):
                result.skipped.append(SkippedDoc(title=c.title, source_key=c.source_key, reason="already in the store"))
                continue
            if len(result.added) >= room:
                result.skipped.append(SkippedDoc(title=c.title, source_key=c.source_key,
                                                 reason="over the new-document limit for this call or today"))
                continue
            doc = await self._ingest(req, group, result, rule.shelf)
            if doc is None:
                result.skipped.append(SkippedDoc(title=c.title, source_key=c.source_key,
                                                 reason="no abstract and no open-licensed full text"))
            else:
                result.added.append(doc)

    def _full_text_allowed(self, c: Candidate) -> bool:
        return bool(c.pdf_url and c.license and c.license in self.config.license.full_text)

    async def _ingest(
        self, req: DiscoverRequest, group: _Merged, result: DiscoverResult, shelf: str
    ) -> AddedDoc | None:
        c = group.cand
        if req.full_text and c.doi and not self._full_text_allowed(c):
            try:
                pdf_url, license_ = await src.unpaywall(self.http, c.doi)
            except src.SourceError as exc:
                result.source_errors["unpaywall"] = str(exc)
            else:
                if pdf_url and license_:
                    c.pdf_url, c.license = pdf_url, license_.lower()
                    group.seen_in.append("unpaywall")

        chunks: list[tuple[int, str]] = []
        if req.dry_run:
            modality = "chunk" if req.full_text and self._full_text_allowed(c) else "abstract"
            return AddedDoc(source_key=c.source_key, title=c.title, year=c.year, source="+".join(group.seen_in),
                            url=c.url, license=c.license, modality=modality, rows=0)
        if req.full_text and self._full_text_allowed(c):
            try:
                pdf = await fetch_pdf(self.http, c.pdf_url or "", max_bytes=int(self.config.limits.max_pdf_mb * 2**20))
                chunks = chunk_pages(pdf.pages, max_chunks=self.config.limits.max_chunks_per_doc)
            except src.SourceError as exc:
                result.source_errors[f"pdf:{c.source_key}"] = str(exc)

        if not chunks and not c.abstract:
            return None
        modality = "chunk" if chunks else "abstract"
        doc = AddedDoc(source_key=c.source_key, title=c.title, year=c.year, source="+".join(group.seen_in),
                       url=c.url, license=c.license, modality=modality, rows=0)

        fetched_at = utcnow().isoformat()
        texts = ([c.abstract] if c.abstract else []) + [t for _, t in chunks]
        vectors = await self.embedder.embed_documents(texts)  # type: ignore[union-attr]
        common: dict[str, Any] = dict(
            title=c.title, year=c.year, doi=c.doi, url=c.url, shelf=shelf, authors=[a for a in c.authors if a][:50],
            cited_by=c.cited_by, kind="discovered", arxiv_id=c.arxiv_id, content_hash=c.content_hash,
            source=doc.source, license=c.license or "unknown", fetched_at=fetched_at,
            requested_by=result.requested_by, discovery_run=result.run_id,
        )
        rows: list[ItemRow] = []
        vec = iter(vectors)
        if c.abstract:
            rows.append(ItemRow(id=f"{c.source_key}#a", modality="abstract", vector=next(vec), text=c.abstract,
                                **common))
        for n, (page, text) in enumerate(chunks):
            rows.append(ItemRow(id=f"{c.source_key}#{n}", modality="chunk", vector=next(vec), text=text, page=page,
                                **common))
        await self.store.upsert(AddItemsRequest(corpus=req.corpus, source_key=c.source_key, shelf=shelf, rows=rows))
        doc.rows = len(rows)
        await self.log.add_doc(result.run_id, req.corpus, result.namespace, doc, result.requested_by, fetched_at)
        return doc
