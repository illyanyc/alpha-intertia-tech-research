"""More legitimate full-text candidates for papers whose OpenAlex PDF links did not work.

Each source turns a paper's metadata into ``Candidate`` URLs; ``LegitFetcher`` still does every download
(robots.txt, shadow-library blocklist, per-host rate limit, real-PDF check). Sources only call public APIs,
each behind its own minimum interval, and give up on a 429 or error instead of retrying around a limit.

- ``open_access_landings``: OA locations that have a landing page but no PDF link (handle.net, DSpace, EPrints,
  Pure, OJS, OSTI pages), plus the paper's own landing page when it is a repository or a PDF. The fetcher
  follows the page's ``citation_pdf_url`` (the Highwire tag Google Scholar indexes).
- ``UnpaywallSource``: every OA location, not just the best one. A paper without a DOI gets one from a
  Crossref title search first (exact normalized title, year within one).
- ``OstiSource``: US DOE OSTI records by exact title (DOE-funded reports and accepted manuscripts).
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Protocol
from urllib.parse import quote, urlparse

import httpx

UNPAYWALL = "https://api.unpaywall.org/v2/"
CROSSREF = "https://api.crossref.org/works"
OSTI = "https://www.osti.gov/api/v1/records"
# Publisher sites that serve bots a challenge page or a robots.txt disallow for PDFs (measured 9 Dec 2026), so
# their landing pages never lead to a PDF; their OA papers need the publisher's API instead.
NO_BOT_PDF_HOSTS = (
    "ieeexplore.ieee.org", "sciencedirect.com", "linkinghub.elsevier.com", "onlinelibrary.wiley.com",
    "tandfonline.com", "hindawi.com", "link.springer.com", "researchgate.net", "academia.edu",
)
_NON_WORD = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class Candidate:
    url: str
    license: str | None
    source: str
    landing: bool = False  # an HTML page whose citation_pdf_url is the PDF
    doi: str | None = None  # a DOI this source resolved for a paper that had none


class Source(Protocol):
    name: str

    async def candidates(self, meta: dict[str, Any]) -> list[Candidate]: ...


def normalize_title(title: str | None) -> str:
    return _NON_WORD.sub(" ", (title or "").lower()).strip()


def same_title(a: str | None, b: str | None) -> bool:
    x, y = normalize_title(a), normalize_title(b)
    return len(x) >= 12 and (x == y or SequenceMatcher(None, x, y).ratio() >= 0.95)


def host_of(url: str | None) -> str:
    return (urlparse(url or "").hostname or "").lower()


def no_bot_pdf(url: str | None) -> bool:
    h = host_of(url)
    return any(h == s or h.endswith("." + s) for s in NO_BOT_PDF_HOSTS)


def open_access_landings(meta: dict[str, Any]) -> list[Candidate]:
    out: list[Candidate] = []
    for loc in meta.get("locations") or []:
        url = loc.get("landing_page_url")
        if url and not loc.get("pdf_url") and not no_bot_pdf(url):
            out.append(Candidate(url, loc.get("license"), "openalex-landing", landing=True))
    own = meta.get("landing_url")
    if own and "doi.org/" not in own and not no_bot_pdf(own):
        out.append(Candidate(own, meta.get("license"), "landing", landing=True))
    return out


@dataclass
class ApiLimiter:
    """Minimum seconds between two calls to one API, across every concurrent fetch."""

    intervals: dict[str, float]
    _last: dict[str, float] = field(default_factory=dict)
    _locks: dict[str, asyncio.Lock] = field(default_factory=dict)

    async def wait(self, api: str) -> None:
        async with self._locks.setdefault(api, asyncio.Lock()):
            delay = self.intervals.get(api, 1.0) - (time.monotonic() - self._last.get(api, 0.0))
            if delay > 0:
                await asyncio.sleep(delay)
            self._last[api] = time.monotonic()


DEFAULT_INTERVALS = {"unpaywall": 0.12, "crossref": 1.0, "osti": 1.0}


async def _get_json(client: httpx.AsyncClient, limiter: ApiLimiter, api: str, url: str,
                    **kw: Any) -> Any | None:
    await limiter.wait(api)
    try:
        resp = await client.get(url, timeout=30, **kw)
    except httpx.HTTPError:
        return None
    if resp.status_code != 200:
        return None
    try:
        return resp.json()
    except ValueError:
        return None


@dataclass
class CrossrefDois:
    client: httpx.AsyncClient
    limiter: ApiLimiter
    mailto: str

    async def resolve(self, title: str, year: int | None) -> str | None:
        if len(normalize_title(title)) < 12:
            return None
        body = await _get_json(self.client, self.limiter, "crossref", CROSSREF, params={
            "query.bibliographic": title[:300], "rows": 5, "select": "DOI,title,issued", "mailto": self.mailto})
        for item in ((body or {}).get("message") or {}).get("items") or []:
            if not same_title((item.get("title") or [""])[0], title):
                continue
            issued = (((item.get("issued") or {}).get("date-parts") or [[None]])[0] or [None])[0]
            if year and issued and abs(int(issued) - year) > 1:
                continue
            return str(item["DOI"]).lower()
        return None


@dataclass
class UnpaywallSource:
    client: httpx.AsyncClient
    limiter: ApiLimiter
    email: str
    crossref: CrossrefDois | None = None
    name: str = "unpaywall"

    async def candidates(self, meta: dict[str, Any]) -> list[Candidate]:
        doi, resolved = meta.get("doi"), None
        if not doi and self.crossref is not None:
            doi = resolved = await self.crossref.resolve(meta.get("title") or "", meta.get("year"))
        if not doi:
            return []
        body = await _get_json(self.client, self.limiter, "unpaywall", UNPAYWALL + quote(doi, safe="/"),
                               params={"email": self.email})
        out: list[Candidate] = []
        for loc in (body or {}).get("oa_locations") or []:
            src = f"unpaywall:{loc.get('host_type') or 'unknown'}"
            if loc.get("url_for_pdf") and not no_bot_pdf(loc["url_for_pdf"]):
                out.append(Candidate(loc["url_for_pdf"], loc.get("license"), src, doi=resolved))
            landing = loc.get("url_for_landing_page")
            if landing and not loc.get("url_for_pdf") and not no_bot_pdf(landing):
                out.append(Candidate(landing, loc.get("license"), src, landing=True, doi=resolved))
        return out


@dataclass
class OstiSource:
    client: httpx.AsyncClient
    limiter: ApiLimiter
    name: str = "osti"

    async def candidates(self, meta: dict[str, Any]) -> list[Candidate]:
        title = meta.get("title") or ""
        if len(normalize_title(title)) < 12:
            return []
        body = await _get_json(self.client, self.limiter, "osti", OSTI,
                               params={"title": f'"{title[:250]}"', "rows": 3},
                               headers={"Accept": "application/json"})
        out: list[Candidate] = []
        for rec in body if isinstance(body, list) else []:
            if not same_title(rec.get("title"), title):
                continue
            for link in rec.get("links") or []:
                if link.get("rel") == "fulltext" and link.get("href"):
                    out.append(Candidate(link["href"], None, "osti"))
        return out
