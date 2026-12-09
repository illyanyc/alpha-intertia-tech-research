"""OpenAlex: core-set selection, metadata for referenced works, and the per-hop pruning rule.

Every request costs $0.0001 against a daily budget ($0.10 shared per IP without a key, $1 with a free
``OPENALEX_API_KEY``). The client counts requests so the job can charge them to its ingest cap, and raises
``OpenAlexBudget`` on HTTP 429 so the job pauses instead of failing.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
from pydantic import BaseModel, Field

API = "https://api.openalex.org"
SELECT = ",".join([
    "id", "doi", "title", "publication_year", "cited_by_count", "referenced_works", "primary_topic",
    "open_access", "best_oa_location", "locations", "authorships", "abstract_inverted_index", "ids",
    "primary_location", "type",
])
IDS_PER_REQUEST = 100
MAX_ATTEMPTS = 8
USD_PER_REQUEST = 0.0001
MAX_PAGED_RESULTS = 10_000  # OpenAlex's limit for page= paging; deeper needs cursor= and an API key


class OpenAlexBudget(RuntimeError):
    """The daily request budget is spent (HTTP 429)."""


class PruneRule(BaseModel):
    """Keep a referenced paper only if it is plausibly about the topic (see the corpus-expansion plan)."""

    core_topics: list[str]
    allowed_fields: list[str] = Field(default_factory=lambda: [
        "Engineering", "Energy", "Physics and Astronomy", "Mathematics", "Computer Science"])
    min_parents: int = 2
    classic_citations: int = 50
    require_year: bool = True


def short_id(openalex_url: str) -> str:
    return openalex_url.rsplit("/", 1)[-1]


def abstract_from_index(inverted: dict[str, list[int]] | None) -> str:
    if not inverted:
        return ""
    return " ".join(w for _, w in sorted((p, w) for w, ps in inverted.items() for p in ps))


def authorship(a: dict[str, Any] | None) -> dict[str, Any]:
    """Author and institution ids for the graph's authored_by and affiliated_with edges."""
    author = (a or {}).get("author") or {}
    return {
        "author": {k: author.get(k) for k in ("id", "display_name", "orcid")},
        "institutions": [{k: i.get(k) for k in ("id", "display_name", "ror", "country_code")}
                         for i in ((a or {}).get("institutions") or [])[:5] if i],
    }


def to_meta(w: dict[str, Any]) -> dict[str, Any]:
    topic = w.get("primary_topic") or {}
    best = w.get("best_oa_location") or {}
    loc = w.get("primary_location") or {}
    locations = [
        {"pdf_url": x.get("pdf_url"), "landing_page_url": x.get("landing_page_url"), "license": x.get("license"),
         "version": x.get("version"), "host": ((x.get("source") or {}).get("display_name"))}
        for x in (w.get("locations") or []) if x.get("pdf_url") or x.get("is_oa")
    ]
    doi = (w.get("doi") or "").replace("https://doi.org/", "") or None
    return {
        "openalex_id": short_id(w["id"]),
        "doi": doi,
        "title": w.get("title") or "",
        "year": w.get("publication_year"),
        "cited_by": w.get("cited_by_count") or 0,
        "refs": [short_id(r) for r in (w.get("referenced_works") or [])],
        "topic": short_id(topic["id"]) if topic.get("id") else None,
        "field": ((topic.get("field") or {}).get("display_name")),
        "venue": ((loc.get("source") or {}).get("display_name")),
        "authors": [((a.get("author") or {}).get("display_name") or "") for a in (w.get("authorships") or [])][:20],
        "authorships": [authorship(a) for a in (w.get("authorships") or [])[:20]],
        "abstract": abstract_from_index(w.get("abstract_inverted_index")),
        "oa_status": (w.get("open_access") or {}).get("oa_status"),
        "license": best.get("license"),
        "landing_url": loc.get("landing_page_url") or (f"https://doi.org/{doi}" if doi else None),
        "locations": locations,
        "pmcid": (w.get("ids") or {}).get("pmcid"),
        "type": w.get("type"),
    }


def keep(meta: dict[str, Any], parent_count: int, rule: PruneRule) -> tuple[bool, str]:
    if not meta.get("title"):
        return False, "no title"
    if rule.require_year and not meta.get("year"):
        return False, "no year"
    in_topic = meta.get("topic") in rule.core_topics
    if meta.get("field") not in rule.allowed_fields and not in_topic:
        return False, f"field {meta.get('field')!r} outside the allowlist"
    if in_topic:
        return True, "core topic"
    if parent_count >= rule.min_parents:
        return True, f"cited by {parent_count} kept papers"
    if (meta.get("cited_by") or 0) >= rule.classic_citations:
        return True, "classic (highly cited)"
    return False, "off-topic and cited by too few kept papers"


class OpenAlexClient:
    def __init__(self, *, mailto: str | None = None, api_key: str | None = None, min_interval_s: float = 0.15,
                 client: httpx.AsyncClient | None = None) -> None:
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
        self._params: dict[str, str] = {}
        if mailto:
            self._params["mailto"] = mailto
        if api_key:
            self._params["api_key"] = api_key
        self._interval = min_interval_s
        self._last = 0.0
        self._lock = asyncio.Lock()
        self.requests = 0
        self.spent_usd = 0.0  # from OpenAlex's own x-ratelimit-cost-usd header (searches cost 10x a filter)

    async def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            wait = self._interval - (time.monotonic() - self._last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = time.monotonic()
        for attempt in range(MAX_ATTEMPTS):
            resp = await self._client.get(f"{API}/{path}", params={**params, **self._params})
            self.requests += 1
            self.spent_usd += float(resp.headers.get("x-ratelimit-cost-usd") or 0) if resp.status_code == 200 else 0
            if resp.status_code == 429:
                # Per-second limits (e.g. 1/s for searches with more than 5 boolean operators) send no budget
                # header; only a reported remaining budget near zero means the daily budget is spent.
                left = resp.headers.get("x-ratelimit-remaining-usd")
                if (left is None or float(left) > 0.002) and attempt < MAX_ATTEMPTS - 1:
                    retry_after = float(resp.headers.get("retry-after") or 0)
                    await asyncio.sleep(min(retry_after + 0.2 if retry_after else 2 * 2 ** attempt, 60))
                    continue
                raise OpenAlexBudget(resp.headers.get("x-ratelimit-reset", "") or "daily budget spent")
            if resp.status_code >= 500:
                await asyncio.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            return resp.json()
        resp.raise_for_status()
        return resp.json()

    async def search(self, filter_: str, *, max_results: int,
                     sort: str = "cited_by_count:desc") -> list[dict[str, Any]]:
        """Cursor paging needs an API key; without one, page paging (OpenAlex allows up to 10,000 results)."""
        out: list[dict[str, Any]] = []
        params: dict[str, Any] = {"filter": filter_, "sort": sort, "per_page": 200, "select": SELECT}
        if "api_key" in self._params:
            cursor: str | None = "*"
            while cursor and len(out) < max_results:
                data = await self._get("works", {**params, "cursor": cursor})
                out.extend(to_meta(w) for w in data.get("results", []))
                cursor = (data.get("meta") or {}).get("next_cursor")
                if not data.get("results"):
                    break
            return out[:max_results]
        page = 1
        while len(out) < min(max_results, MAX_PAGED_RESULTS):
            data = await self._get("works", {**params, "page": page})
            results = data.get("results", [])
            out.extend(to_meta(w) for w in results)
            if len(results) < 200:
                break
            page += 1
        return out[:max_results]

    async def count(self, filter_: str) -> int:
        data = await self._get("works", {"filter": filter_, "per_page": 1, "select": "id"})
        return int((data.get("meta") or {}).get("count") or 0)

    async def works(self, ids: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i in range(0, len(ids), IDS_PER_REQUEST):
            chunk = ids[i:i + IDS_PER_REQUEST]
            data = await self._get("works", {"filter": "openalex_id:" + "|".join(chunk),
                                             "per_page": IDS_PER_REQUEST, "select": SELECT})
            out.extend(to_meta(w) for w in data.get("results", []))
        return out

    async def aclose(self) -> None:
        await self._client.aclose()
