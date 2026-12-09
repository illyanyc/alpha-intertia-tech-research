"""Backfill the document registry from rows already in Turbopuffer (written before the registry existed).

Scans each corpus namespace in id order without vectors, groups rows by source key, and records each source
the same way ``Store.upsert`` does. Idempotent: running it again rewrites the same rows.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import Any

from research.bulk.registry import DocRegistry
from research.store import CORPUS_NAMESPACES, Store, read, rows_of

log = logging.getLogger("research.bulk.backfill")
PAGE = 1000


async def scan(store: Store, corpus: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    after: str | None = None
    while True:
        kw: dict[str, Any] = {"rank_by": ("id", "asc"), "top_k": PAGE, "exclude_attributes": ["vector"]}
        if after is not None:
            kw["filters"] = ("id", "Gt", after)
        rows = rows_of(await read(store.ns(corpus), "query", **kw))
        out.extend(rows)
        if len(rows) < PAGE:
            return out
        after = str(rows[-1]["id"])


async def backfill_registry(store: Store, registry: DocRegistry) -> dict[str, int]:
    """Register every source in every corpus namespace. Returns documents registered per corpus."""
    counts: dict[str, int] = {}
    for corpus in CORPUS_NAMESPACES:
        by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in await scan(store, corpus):
            if row.get("key"):
                by_key[str(row["key"])].append(row)
        for key, rows in by_key.items():
            if registry.get(corpus, key) is None:
                await asyncio.to_thread(registry.record_upsert, corpus, key, rows)
        counts[corpus] = len(by_key)
        log.info("registry backfill: %s has %d documents", corpus, len(by_key))
    return counts
