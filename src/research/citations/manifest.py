"""The raw-file manifest: one row per source (paper key) that entered a corpus namespace.

``Store.upsert`` records each source as it is written, with its file key, URL, DOI, arXiv id, and
content hash. Sources written before the manifest existed are recorded once by ``backfill`` from the
namespace itself (origin ``backfill``). A cited row whose source is missing here was written around
the store (or its source was removed) and fails the citation check.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from research.citations.db import CitationDB
from research.models import AddItemsRequest
from research.store import CORPUS_NAMESPACES, Store, read, rows_of

# Versioned so a new version reruns the backfill once. v2 (11 Dec 2026): abstract-only rows the crawl wrote
# before its writer recorded upserts (e.g. openalex:W3042769721, a "wanted" paper with one abstract row) were
# in the store but not here, so citing them failed with not_in_manifest.
BACKFILL_CURSOR = "manifest_backfilled_v2"
PAGE = 1000


def source_key(evidence_id: str) -> str:
    return evidence_id.split("#", 1)[0]


def upsert_recorder(db: CitationDB) -> Callable[[AddItemsRequest], Awaitable[None]]:
    async def record(req: AddItemsRequest) -> None:
        first = req.rows[0].model_dump(exclude_none=True)
        attrs = {k: next((getattr(r, k) for r in req.rows if getattr(r, k, None)), first.get(k))
                 for k in ("file", "url", "doi", "arxiv_id", "content_hash")}
        await db.record_source(req.corpus, req.source_key, attrs, origin="upsert")

    return record


async def backfill(store: Store, db: CitationDB, corpora: list[str] | None = None) -> int:
    """Record every source key already in the namespaces. Pages by id; returns sources recorded."""
    recorded = 0
    for corpus in corpora or list(CORPUS_NAMESPACES):
        ns = store.ns(corpus)
        seen: set[str] = set()
        last: str | None = None
        while True:
            q: dict[str, object] = {"rank_by": ("id", "asc"), "top_k": PAGE, "exclude_attributes": ["vector", "text"]}
            if last is not None:
                q["filters"] = ("id", "Gte", last)
            rows = [r for r in rows_of(await read(ns, "query", **q)) if str(r.get("id")) != last]
            if not rows:
                break
            for row in rows:
                key = str(row.get("key") or source_key(str(row["id"])))
                if key not in seen:
                    seen.add(key)
                    await db.record_source(corpus, key, row, origin="backfill")
                    recorded += 1
            last = str(rows[-1]["id"])
            if len(rows) < PAGE - 1:
                break
    await db.set_cursor(BACKFILL_CURSOR, str(recorded))
    return recorded
