"""Full text from legitimate sources only.

Candidates, in order: the PDF links of the open-access locations OpenAlex reports (publisher OA, PubMed
Central, arXiv, CORE, institutional and author repositories), the paper's own landing page when it is on a
government or regulator site, the landing pages of OA locations without a PDF link (followed through their
``citation_pdf_url``), then the extra sources in ``research.bulk.sources`` (Unpaywall's every OA location,
OSTI). Never a shadow library: a hostname blocklist is checked before every request and after redirects.
robots.txt is honoured per host, for the final host after redirects too; every host is rate limited, and
every response must actually be a PDF under the size limit.
"""

from __future__ import annotations

import asyncio
import html
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx

from research.bulk.sources import Candidate, Source, open_access_landings

log = logging.getLogger("research.bulk.fetch")
# Bump when the fetcher can find papers it could not before; wanted papers from an older revision are retried.
FETCH_REVISION = 2
USER_AGENT = "alpha-inertia-research/0.2 (private research index; mailto:illya@alphainertia.com)"
SHADOW_LIBRARIES = (
    "sci-hub", "scihub", "libgen", "library.lol", "libgen.rs", "annas-archive", "z-lib", "zlibrary", "1lib",
    "b-ok", "booksc", "bookfi", "singlelogin", "pdfdrive", "freefullpdf", "ebookee", "sci-net",
)
GOV_SUFFIXES = (".gov", ".mil", "nerc.com", "ferc.gov", "osti.gov", "entsoe.eu", "ercot.com", "nrel.gov", "eia.gov")
MAX_BYTES = 25 * 2**20
MAX_LANDING_BYTES = 3 * 2**20
_CITATION_PDF = (
    re.compile(r"""<meta[^>]+name=["']citation_pdf_url["'][^>]+content=["']([^"']+)""", re.I),
    re.compile(r"""<meta[^>]+content=["']([^"']+)["'][^>]+name=["']citation_pdf_url["']""", re.I),
)


class FetchRefused(RuntimeError):
    pass


def blocked(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(s in host for s in SHADOW_LIBRARIES)


def candidate_urls(meta: dict[str, Any]) -> list[tuple[str, str | None]]:
    """(url, license) pairs to try, best first; duplicates and blocked hosts removed."""
    seen: set[str] = set()
    out: list[tuple[str, str | None]] = []

    def add(url: str | None, license_: str | None) -> None:
        if url and url not in seen and not blocked(url) and url.startswith(("http://", "https://")):
            seen.add(url)
            out.append((url, license_))

    locs = meta.get("locations") or []
    for loc in sorted(locs, key=lambda x: (x.get("version") != "publishedVersion", x.get("license") is None)):
        add(loc.get("pdf_url"), loc.get("license"))
    landing = meta.get("landing_url") or ""
    host = (urlparse(landing).hostname or "").lower()
    if any(host.endswith(s) for s in GOV_SUFFIXES):
        add(landing, "public-domain" if host.endswith((".gov", ".mil")) else None)
    return out


def citation_pdf_url(page: str, base: str) -> str | None:
    for pattern in _CITATION_PDF:
        m = pattern.search(page)
        if m:
            return urljoin(base, html.unescape(m.group(1).strip()))
    return None


@dataclass
class Fetched:
    url: str
    data: bytes
    content_type: str
    license: str | None
    source: str = "openalex"
    doi: str | None = None  # resolved by a source for a paper that had no DOI


@dataclass
class LegitFetcher:
    client: httpx.AsyncClient
    per_host_interval_s: float = 1.0
    special_intervals: dict[str, float] = field(default_factory=lambda: {"arxiv.org": 3.0, "export.arxiv.org": 3.0})
    respect_robots: bool = True
    sources: list[Source] = field(default_factory=list)
    follow_landings: bool = True
    _last: dict[str, float] = field(default_factory=dict)
    _locks: dict[str, asyncio.Lock] = field(default_factory=dict)
    _robots: dict[str, RobotFileParser | None] = field(default_factory=dict)
    attempts: int = 0
    successes: int = 0

    async def _wait(self, host: str) -> None:
        lock = self._locks.setdefault(host, asyncio.Lock())
        async with lock:
            gap = self.special_intervals.get(host, self.per_host_interval_s)
            wait = gap - (time.monotonic() - self._last.get(host, 0.0))
            if wait > 0:
                await asyncio.sleep(wait)
            self._last[host] = time.monotonic()

    async def allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        parsed = urlparse(url)
        host = parsed.hostname or ""
        if host not in self._robots:
            rp: RobotFileParser | None = RobotFileParser()
            try:
                resp = await self.client.get(f"{parsed.scheme}://{host}/robots.txt", timeout=10)
                if resp.status_code == 200:
                    rp.parse(resp.text.splitlines())
                elif resp.status_code in (401, 403):
                    rp.disallow_all = True
                else:
                    rp = None  # no robots.txt: allowed
            except httpx.HTTPError:
                rp = None
            self._robots[host] = rp
        rp = self._robots[host]
        return rp is None or rp.can_fetch(USER_AGENT, url)

    async def fetch_one(self, url: str, license_: str | None, *, landing: bool = False,
                        source: str = "openalex") -> Fetched | None:
        """The PDF at ``url``; with ``landing``, an HTML page is followed once through its citation_pdf_url."""
        if blocked(url) or not await self.allowed(url):
            return None
        host = urlparse(url).hostname or ""
        await self._wait(host)
        self.attempts += 1
        final = url
        try:
            async with self.client.stream("GET", url, follow_redirects=True, timeout=60) as resp:
                final = str(resp.url)
                if blocked(final):
                    raise FetchRefused(f"redirected to a blocked host: {resp.url.host}")
                if resp.status_code != 200 or (final != url and not await self.allowed(final)):
                    return None
                ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                limit = MAX_LANDING_BYTES if landing and ctype in ("text/html", "application/xhtml+xml") else MAX_BYTES
                buf = bytearray()
                async for chunk in resp.aiter_bytes():
                    buf += chunk
                    if len(buf) > limit:
                        if limit == MAX_LANDING_BYTES:
                            break
                        return None
        except (httpx.HTTPError, FetchRefused):
            return None
        data = bytes(buf)
        if data[:5] == b"%PDF-":
            self.successes += 1
            return Fetched(url=final, data=data, content_type="application/pdf", license=license_, source=source)
        if landing and ctype in ("text/html", "application/xhtml+xml"):
            pdf = citation_pdf_url(data.decode("utf-8", "replace"), final)
            if pdf and pdf != url:
                return await self.fetch_one(pdf, license_, source=source)
        return None

    async def try_candidate(self, c: Candidate) -> Fetched | None:
        got = await self.fetch_one(c.url, c.license, landing=c.landing, source=c.source)
        if got is not None and c.doi:
            got.doi = c.doi
        return got

    async def fetch(self, meta: dict[str, Any]) -> Fetched | None:
        tried: set[str] = set()
        for url, license_ in candidate_urls(meta):
            tried.add(url)
            # OpenAlex sometimes lists a repository's HTML record page as the pdf_url
            got = await self.fetch_one(url, license_, landing=self.follow_landings)
            if got is not None:
                return got
        if self.follow_landings:
            for c in open_access_landings(meta):
                if c.url not in tried:
                    tried.add(c.url)
                    if got := await self.try_candidate(c):
                        return got
        for source in self.sources:
            try:
                found = await source.candidates(meta)
            except Exception:  # noqa: BLE001 - one source's bad response must not stop the window
                log.warning("source %s failed for %s", source.name, meta.get("openalex_id"), exc_info=True)
                continue
            for c in found:
                if c.url not in tried:
                    tried.add(c.url)
                    if got := await self.try_candidate(c):
                        return got
        return None
