"""DOI and arXiv identifiers: parsing, and resolution against cached metadata.

Lookups go to Crossref (DOIs) and the arXiv API (arXiv ids), each behind its own minimum interval,
with a per-run lookup limit. Results are cached in ``state/citations.sqlite``: a resolved id forever,
a not-found id for ``not_found_ttl_days``. A lookup that cannot run (offline, rate limit, error) is
``pending`` and is not cached, so a later sweep retries it.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import xml.etree.ElementTree as ET  # noqa: S405 - arXiv Atom; expat does not resolve external entities
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import quote

import httpx

from research.citations.db import CitationDB
from research.citations.models import IdentifierStatus
from research.citations.settings import ResolveSettings

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>\]\[(){}]+)", re.I)
ARXIV_NEW = r"\d{4}\.\d{4,5}(?:v\d+)?"
ARXIV_OLD = r"[a-z][a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?"
ARXIV_RE = re.compile(rf"(?:arxiv(?:\.org/(?:abs|pdf)/|:\s?|\s)\s?)({ARXIV_NEW}|{ARXIV_OLD})", re.I)
CROSSREF = "api.crossref.org"
ARXIV_API = "export.arxiv.org"
ARXIV_DOI_PREFIX = "10.48550/arxiv."
_ATOM = "{http://www.w3.org/2005/Atom}"

# (url) -> (status code, body). Tests inject a fake; production wraps httpx.
Fetcher = Callable[[str], Awaitable[tuple[int, str]]]


def normalize_doi(doi: str) -> str:
    return doi.strip().rstrip(".,;:").lower()


def normalize_arxiv(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id.strip()).lower()


def doi_identifier(doi: str) -> str:
    """``doi:...``, except arXiv's own DOIs (10.48550/arXiv.<id>, registered with DataCite, so Crossref answers
    404), which become the ``arxiv:<id>`` the arXiv API resolves."""
    d = normalize_doi(doi)
    return f"arxiv:{normalize_arxiv(d[len(ARXIV_DOI_PREFIX):])}" if d.startswith(ARXIV_DOI_PREFIX) else f"doi:{d}"


def find_identifiers(text: str) -> list[str]:
    """Every ``doi:...`` and ``arxiv:...`` identifier written in ``text``, in order, deduplicated."""
    found = [doi_identifier(m.group(1)) for m in DOI_RE.finditer(text or "")]
    found += [f"arxiv:{normalize_arxiv(m.group(1))}" for m in ARXIV_RE.finditer(text or "")]
    return list(dict.fromkeys(found))


def identifier_for(attrs: dict[str, Any], citation: str = "") -> str | None:
    """The canonical identifier of a stored row: its DOI, else its arXiv id, else one in its citation."""
    if attrs.get("doi"):
        return doi_identifier(str(attrs["doi"]))
    if attrs.get("arxiv_id"):
        return f"arxiv:{normalize_arxiv(str(attrs['arxiv_id']))}"
    ids = find_identifiers(" ".join(str(x) for x in (citation, attrs.get("url") or "")))
    return ids[0] if ids else None


def parse_crossref(body: str) -> dict[str, Any]:
    msg = json.loads(body).get("message", {})
    parts = (msg.get("issued") or msg.get("published") or {}).get("date-parts") or [[None]]
    return {
        "title": (msg.get("title") or [""])[0],
        "authors": [" ".join(x for x in (a.get("given"), a.get("family")) if x) or a.get("name", "")
                    for a in msg.get("author") or []],
        "year": parts[0][0] if parts and parts[0] else None,
        "venue": (msg.get("container-title") or [""])[0],
        "volume": msg.get("volume"),
        "pages": msg.get("page"),
        "publisher": msg.get("publisher"),
        "type": msg.get("type"),
        "url": msg.get("URL"),
    }


def parse_arxiv(body: str) -> dict[str, Any] | None:
    root = ET.fromstring(body)  # noqa: S314 - see the import note
    for entry in root.findall(f"{_ATOM}entry"):
        entry_id = entry.findtext(f"{_ATOM}id") or ""
        title = " ".join((entry.findtext(f"{_ATOM}title") or "").split())
        if "api/errors" in entry_id or not title:
            continue
        published = entry.findtext(f"{_ATOM}published") or ""
        return {
            "title": title,
            "authors": [a.findtext(f"{_ATOM}name") or "" for a in entry.findall(f"{_ATOM}author")],
            "year": int(published[:4]) if published[:4].isdigit() else None,
            "venue": "arXiv",
            "type": "article",
            "url": entry_id,
        }
    return None


class IdentifierResolver:
    def __init__(self, db: CitationDB, settings: ResolveSettings, fetcher: Fetcher | None = None,
                 *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        self.db = db
        self.settings = settings
        self.fetcher = fetcher if settings.online else None
        self._clock = clock
        self._sleep = sleep
        self._last: dict[str, float] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self.lookups = 0

    def new_run(self) -> None:
        self.lookups = 0

    async def resolve(self, identifier: str) -> tuple[IdentifierStatus, dict[str, Any]]:
        cached = await self.db.get_metadata(identifier, self.settings.not_found_ttl_days)
        if cached is not None:
            status, body = cached
            return ("resolved" if status == "resolved" else "not_found"), body
        if self.fetcher is None or self.lookups >= self.settings.max_lookups_per_run:
            return "pending", {}
        kind, _, value = identifier.partition(":")
        if kind == "doi":
            host, url = CROSSREF, f"https://{CROSSREF}/works/{quote(value, safe='/')}"
        elif kind == "arxiv":
            host, url = ARXIV_API, f"https://{ARXIV_API}/api/query?id_list={quote(value, safe='/')}&max_results=1"
        else:
            return "none", {}
        self.lookups += 1
        try:
            code, body = await self._fetch(host, url)
        except Exception:  # noqa: BLE001 - offline, timeout, or refused: retry on a later sweep
            return "pending", {}
        if code == 404:
            await self.db.put_metadata(identifier, "not_found", {})
            return "not_found", {}
        if code != 200:
            return "pending", {}
        try:
            meta = parse_crossref(body) if kind == "doi" else parse_arxiv(body)
        except (ValueError, ET.ParseError):
            return "pending", {}
        if meta is None:
            await self.db.put_metadata(identifier, "not_found", {})
            return "not_found", {}
        await self.db.put_metadata(identifier, "resolved", meta)
        return "resolved", meta

    async def _fetch(self, host: str, url: str) -> tuple[int, str]:
        lock = self._locks.setdefault(host, asyncio.Lock())
        async with lock:
            interval = self.settings.min_interval_s.get(host, 1.0)
            wait = self._last.get(host, -1e18) + interval - self._clock()
            if wait > 0:
                await self._sleep(wait)
            self._last[host] = self._clock()
            assert self.fetcher is not None
            return await self.fetcher(url)


def http_fetcher(contact_email: str | None, timeout_s: float) -> Fetcher:
    """Production fetcher over httpx. Crossref's polite pool asks for a contact address."""
    agent = "alpha-inertia-research/0.1" + (f" (mailto:{contact_email})" if contact_email else "")
    client = httpx.AsyncClient(timeout=timeout_s, headers={"User-Agent": agent}, follow_redirects=True)

    async def fetch(url: str) -> tuple[int, str]:
        resp = await client.get(url)
        return resp.status_code, resp.text

    return fetch
