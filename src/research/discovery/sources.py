"""Free literature sources: arXiv, OpenAlex, Semantic Scholar, CORE, and Unpaywall for open PDFs.

Each source is one request builder plus one pure ``parse_*`` function, so tests replay recorded
responses through ``httpx.MockTransport`` and never open a socket. Every request waits on a
per-source minimum interval first. A 429 or any other error is reported for that source and
the run continues with the others; nothing retries in a loop or rotates addresses to get around
a provider's limit.
"""

from __future__ import annotations

import asyncio
import re
import time
import xml.etree.ElementTree as ET  # noqa: S405 - arXiv Atom; expat does not resolve external entities
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

from research.discovery.models import Candidate

ARXIV_URL = "https://export.arxiv.org/api/query"
OPENALEX_URL = "https://api.openalex.org/works"
S2_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
CORE_URL = "https://api.core.ac.uk/v3/search/works/"
UNPAYWALL_URL = "https://api.unpaywall.org/v2/"
S2_FIELDS = "title,abstract,year,externalIds,openAccessPdf,authors,citationCount,url"
OPENALEX_SELECT = (
    "id,doi,title,publication_year,authorships,abstract_inverted_index,best_oa_location,ids,cited_by_count"
)
ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_QUERY_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*")


class SourceError(RuntimeError):
    pass


class RateLimiter:
    """Minimum seconds between two requests to one source, across every caller in this process."""

    def __init__(
        self,
        intervals: dict[str, float],
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._intervals = intervals
        self._clock = clock
        self._sleep = sleep
        self._last: dict[str, float] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def wait(self, name: str) -> None:
        lock = self._locks.setdefault(name, asyncio.Lock())
        async with lock:
            interval = self._intervals.get(name, 1.0)
            last = self._last.get(name)
            if last is not None:
                delay = last + interval - self._clock()
                if delay > 0:
                    await self._sleep(delay)
            self._last[name] = self._clock()


@dataclass(slots=True)
class SourceKeys:
    """Optional keys and the contact address, all read from the environment by Settings."""

    contact_email: str | None = None
    openalex_api_key: str | None = None
    s2_api_key: str | None = None
    core_api_key: str | None = None


@dataclass(slots=True)
class Http:
    client: httpx.AsyncClient
    limiter: RateLimiter
    keys: SourceKeys = field(default_factory=SourceKeys)

    @property
    def user_agent(self) -> str:
        contact = f"; mailto:{self.keys.contact_email}" if self.keys.contact_email else ""
        return f"alpha-inertia-research-discovery/0.1 (+https://github.com/illyanyc/alpha-intertia-tech-research{contact})"

    async def get(self, source: str, url: str, *, params: dict[str, Any] | None = None,
                  headers: dict[str, str] | None = None, missing_ok: bool = False) -> httpx.Response | None:
        await self.limiter.wait(source)
        try:
            resp = await self.client.get(url, params=params, headers={"User-Agent": self.user_agent, **(headers or {})})
        except httpx.HTTPError as exc:
            raise SourceError(f"{source}: {type(exc).__name__}") from exc
        if resp.status_code == 404 and missing_ok:
            return None
        if resp.status_code == 429:
            raise SourceError(f"{source}: rate limited (HTTP 429); not retried")
        if resp.status_code >= 400:
            raise SourceError(f"{source}: HTTP {resp.status_code}")
        return resp


# --------------------------------------------------------------------------- parsers


def _text(el: ET.Element | None) -> str:
    return " ".join((el.text or "").split()) if el is not None else ""


def parse_arxiv(xml_text: str) -> list[Candidate]:
    root = ET.fromstring(xml_text)  # noqa: S314 - see module import note
    out: list[Candidate] = []
    for entry in root.findall("a:entry", ATOM):
        abs_url = _text(entry.find("a:id", ATOM))
        arxiv_id = abs_url.rsplit("/abs/", 1)[-1] if "/abs/" in abs_url else ""
        if not arxiv_id:
            continue
        pdf = next((ln.get("href") for ln in entry.findall("a:link", ATOM) if ln.get("title") == "pdf"), None)
        published = _text(entry.find("a:published", ATOM))
        out.append(Candidate(
            source="arxiv",
            title=_text(entry.find("a:title", ATOM)),
            abstract=_text(entry.find("a:summary", ATOM)),
            year=int(published[:4]) if published[:4].isdigit() else None,
            doi=_text(entry.find("arxiv:doi", ATOM)) or None,
            arxiv_id=arxiv_id,
            authors=[_text(a.find("a:name", ATOM)) for a in entry.findall("a:author", ATOM)],
            url=abs_url.replace("http://", "https://", 1),
            pdf_url=pdf,
        ))
    return out


def openalex_abstract(inverted: dict[str, list[int]] | None) -> str:
    if not inverted:
        return ""
    slots: dict[int, str] = {}
    for word, positions in inverted.items():
        for p in positions:
            slots[p] = word
    return " ".join(slots[i] for i in sorted(slots))


def parse_openalex(body: dict[str, Any]) -> tuple[list[Candidate], float]:
    out: list[Candidate] = []
    for w in body.get("results") or []:
        oa = w.get("best_oa_location") or {}
        ids = w.get("ids") or {}
        if not w.get("title"):
            continue
        out.append(Candidate(
            source="openalex",
            title=w["title"],
            abstract=openalex_abstract(w.get("abstract_inverted_index")),
            year=w.get("publication_year"),
            doi=w.get("doi"),
            arxiv_id=ids.get("arxiv"),
            authors=[(a.get("author") or {}).get("display_name", "") for a in w.get("authorships") or []],
            url=w.get("doi") or w.get("id"),
            pdf_url=oa.get("pdf_url"),
            license=oa.get("license"),
            cited_by=w.get("cited_by_count"),
        ))
    return out, float((body.get("meta") or {}).get("cost_usd") or 0.0)


def parse_semantic_scholar(body: dict[str, Any]) -> list[Candidate]:
    out: list[Candidate] = []
    for p in body.get("data") or []:
        ext = p.get("externalIds") or {}
        pdf = p.get("openAccessPdf") or {}
        if not p.get("title"):
            continue
        out.append(Candidate(
            source="semantic_scholar",
            title=p["title"],
            abstract=p.get("abstract") or "",
            year=p.get("year"),
            doi=ext.get("DOI"),
            arxiv_id=ext.get("ArXiv"),
            authors=[a.get("name", "") for a in p.get("authors") or []],
            url=p.get("url"),
            pdf_url=pdf.get("url") or None,
            license=pdf.get("license"),
            cited_by=p.get("citationCount"),
        ))
    return out


def parse_core(body: dict[str, Any]) -> list[Candidate]:
    out: list[Candidate] = []
    for w in body.get("results") or []:
        if not w.get("title"):
            continue
        year = w.get("yearPublished")
        out.append(Candidate(
            source="core",
            title=w["title"],
            abstract=w.get("abstract") or "",
            year=int(year) if isinstance(year, int | str) and str(year).isdigit() else None,
            doi=w.get("doi"),
            arxiv_id=w.get("arxivId"),
            authors=[a.get("name", "") for a in w.get("authors") or []],
            url=f"https://core.ac.uk/works/{w['id']}" if w.get("id") else None,
            pdf_url=w.get("downloadUrl") or None,
            cited_by=w.get("citationCount"),
        ))
    return out


def parse_unpaywall(body: dict[str, Any]) -> tuple[str | None, str | None]:
    """(pdf url, license) of the best open location, or (None, None)."""
    if not body.get("is_oa"):
        return None, None
    best = body.get("best_oa_location") or {}
    return best.get("url_for_pdf") or None, best.get("license") or None


# --------------------------------------------------------------------------- requests


def arxiv_query(query: str) -> str:
    words = _QUERY_WORD.findall(query)
    return " AND ".join(f"all:{w}" for w in words) or "all:" + quote(query)


async def search_arxiv(http: Http, query: str, n: int) -> list[Candidate]:
    resp = await http.get("arxiv", ARXIV_URL, params={
        "search_query": arxiv_query(query), "start": 0, "max_results": n, "sortBy": "relevance",
    })
    return parse_arxiv(resp.text)


async def search_openalex(http: Http, query: str, n: int) -> tuple[list[Candidate], float]:
    params: dict[str, Any] = {"search": query, "per-page": n, "select": OPENALEX_SELECT}
    if http.keys.contact_email:
        params["mailto"] = http.keys.contact_email
    if http.keys.openalex_api_key:
        params["api_key"] = http.keys.openalex_api_key
    resp = await http.get("openalex", OPENALEX_URL, params=params)
    return parse_openalex(resp.json())


async def search_semantic_scholar(http: Http, query: str, n: int) -> list[Candidate]:
    headers = {"x-api-key": http.keys.s2_api_key} if http.keys.s2_api_key else None
    resp = await http.get("semantic_scholar", S2_URL, params={"query": query, "limit": n, "fields": S2_FIELDS},
                          headers=headers)
    return parse_semantic_scholar(resp.json())


async def search_core(http: Http, query: str, n: int) -> list[Candidate]:
    headers = {"Authorization": f"Bearer {http.keys.core_api_key}"} if http.keys.core_api_key else None
    resp = await http.get("core", CORE_URL, params={"q": query, "limit": n}, headers=headers)
    return parse_core(resp.json())


async def unpaywall(http: Http, doi: str) -> tuple[str | None, str | None]:
    """Unpaywall requires a contact address; without one it is not called."""
    if not http.keys.contact_email:
        return None, None
    resp = await http.get("unpaywall", UNPAYWALL_URL + quote(doi, safe="/"), params={"email": http.keys.contact_email},
                          missing_ok=True)
    return parse_unpaywall(resp.json()) if resp is not None else (None, None)
