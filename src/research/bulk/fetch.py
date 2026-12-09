"""Full text from legitimate sources only.

Candidates, in order: the open-access locations OpenAlex reports (publisher OA, PubMed Central, arXiv,
CORE, institutional and author repositories, which OpenAlex takes from Unpaywall), then the paper's own
landing page when it is on a government or regulator site. Never a shadow library: a hostname blocklist is
checked before every request and after redirects. robots.txt is honoured per host, every host is rate
limited, and every response must actually be a PDF under the size limit.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

USER_AGENT = "alpha-inertia-research/0.2 (private research index; mailto:illya@alphainertia.com)"
SHADOW_LIBRARIES = (
    "sci-hub", "scihub", "libgen", "library.lol", "libgen.rs", "annas-archive", "z-lib", "zlibrary", "1lib",
    "b-ok", "booksc", "bookfi", "singlelogin", "pdfdrive", "freefullpdf", "ebookee", "sci-net",
)
GOV_SUFFIXES = (".gov", ".mil", "nerc.com", "ferc.gov", "osti.gov", "entsoe.eu", "ercot.com", "nrel.gov", "eia.gov")
MAX_BYTES = 25 * 2**20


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


@dataclass
class Fetched:
    url: str
    data: bytes
    content_type: str
    license: str | None


@dataclass
class LegitFetcher:
    client: httpx.AsyncClient
    per_host_interval_s: float = 1.0
    special_intervals: dict[str, float] = field(default_factory=lambda: {"arxiv.org": 3.0, "export.arxiv.org": 3.0})
    respect_robots: bool = True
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

    async def fetch_one(self, url: str, license_: str | None) -> Fetched | None:
        if blocked(url) or not await self.allowed(url):
            return None
        host = urlparse(url).hostname or ""
        await self._wait(host)
        self.attempts += 1
        try:
            async with self.client.stream("GET", url, follow_redirects=True, timeout=60) as resp:
                if blocked(str(resp.url)):
                    raise FetchRefused(f"redirected to a blocked host: {resp.url.host}")
                if resp.status_code != 200:
                    return None
                buf = bytearray()
                async for chunk in resp.aiter_bytes():
                    buf += chunk
                    if len(buf) > MAX_BYTES:
                        return None
                ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        except (httpx.HTTPError, FetchRefused):
            return None
        data = bytes(buf)
        if data[:5] == b"%PDF-" or ctype == "application/pdf":
            if data[:5] != b"%PDF-":
                return None
            self.successes += 1
            return Fetched(url=url, data=data, content_type="application/pdf", license=license_)
        return None

    async def fetch(self, meta: dict[str, Any]) -> Fetched | None:
        for url, license_ in candidate_urls(meta):
            got = await self.fetch_one(url, license_)
            if got is not None:
                return got
        return None
