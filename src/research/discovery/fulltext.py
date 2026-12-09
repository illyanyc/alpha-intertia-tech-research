"""Fetch an open PDF, extract page text with pypdf (BSD; PyMuPDF stays out, it is AGPL), chunk it.

Chunking matches the runbook: 300-word windows, 50-word overlap, the page of the window's first
word on every row. PDF bytes are not written to the vector store; the row keeps the URL.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import ipaddress
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx
from pypdf import PdfReader

from research.discovery.sources import Http, SourceError

CHUNK_WORDS = 300
CHUNK_OVERLAP = 50
MAX_REDIRECTS = 5


def is_safe_url(url: str) -> bool:
    """https only, and never a loopback, private, or link-local address given as a literal."""
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        return False
    host = parts.hostname.lower()
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    return ip.is_global


@dataclass(frozen=True, slots=True)
class FetchedPdf:
    url: str
    sha256: str
    pages: list[str]


async def fetch_pdf(http: Http, url: str, *, max_bytes: int) -> FetchedPdf:
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        if not is_safe_url(current):
            raise SourceError(f"pdf: refused URL {current!r}")
        await http.limiter.wait("pdf")
        try:
            async with http.client.stream("GET", current, headers={"User-Agent": http.user_agent}) as resp:
                if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                    current = urljoin(current, resp.headers["location"])
                    continue
                if resp.status_code != 200:
                    raise SourceError(f"pdf: HTTP {resp.status_code}")
                declared = int(resp.headers.get("content-length") or 0)
                if declared > max_bytes:
                    raise SourceError(f"pdf: {declared} bytes is over the {max_bytes} byte limit")
                buf = bytearray()
                async for part in resp.aiter_bytes():
                    buf.extend(part)
                    if len(buf) > max_bytes:
                        raise SourceError(f"pdf: over the {max_bytes} byte limit")
        except httpx.HTTPError as exc:
            raise SourceError(f"pdf: {type(exc).__name__}") from exc
        data = bytes(buf)
        if not data.startswith(b"%PDF"):
            raise SourceError("pdf: response is not a PDF")
        pages = await asyncio.to_thread(extract_pages, data)
        return FetchedPdf(url=current, sha256=hashlib.sha256(data).hexdigest(), pages=pages)
    raise SourceError("pdf: too many redirects")


def extract_pages(data: bytes) -> list[str]:
    try:
        reader = PdfReader(io.BytesIO(data))
        return [" ".join((page.extract_text() or "").split()) for page in reader.pages]
    except Exception as exc:  # pypdf raises many types on malformed files
        raise SourceError(f"pdf: could not extract text ({type(exc).__name__})") from exc


def chunk_pages(
    pages: list[str], *, words: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP, max_chunks: int = 120
) -> list[tuple[int, str]]:
    """(1-based page, text) windows over the whole document."""
    stream: list[tuple[int, str]] = [(n, w) for n, text in enumerate(pages, start=1) for w in text.split()]
    out: list[tuple[int, str]] = []
    step = words - overlap
    for start in range(0, len(stream), step):
        window = stream[start:start + words]
        if not window:
            break
        out.append((window[0][0], " ".join(w for _, w in window)))
        if len(out) >= max_chunks or start + words >= len(stream):
            break
    return out
