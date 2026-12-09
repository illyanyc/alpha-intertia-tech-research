"""Ingest an epoch config's seed sources into its corpus.

Small and deliberate: it handles the handful of named sources in ``epochs/*.toml``, not a crawl
(the discovery service is the general path). Per source:

* a PDF URL -> pages via pypdf (BSD; PyMuPDF stays out, it is AGPL)
* an HTML page -> visible text
* a GitHub repository URL -> its README
* a DOI -> OpenAlex metadata; the open-access PDF when one exists, otherwise the abstract

Text is chunked into 300-word windows with 50 words of overlap, embedded with the
``search_document:`` prefix, and upserted by id (``{key}#{n}``), so re-running replaces rows.
Anything that cannot be fetched becomes a gap line in the report, never invented text.

    deploy/run-with-env.sh ~/.config/research/service.env -- research-seed-ingest epochs/grid-stability-001.toml
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import re
import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol

import httpx
from pydantic import BaseModel
from pypdf import PdfReader

from research.config import Settings
from research.embedder import DocumentEmbedder, EmbedderError
from research.epoch_configs import EpochConfig, Source, load_config
from research.models import AddItemsRequest, Corpus, ItemRow
from research.runtime import build_embedder, build_store
from research.store import Store

WINDOW = 300
OVERLAP = 50
USER_AGENT = "alpha-inertia-research/0.1 (seed ingest; mailto:illya@alphainertia.com)"
EXTRACT_VERSION = "seed-v1"


@dataclass
class Page:
    page: int | None
    text: str


@dataclass
class Document:
    title: str
    pages: list[Page]
    modality: str = "chunk"  # "abstract" when only the abstract was available
    year: int | None = None
    doi: str | None = None
    url: str | None = None
    notes: list[str] = field(default_factory=list)


class SourceReport(BaseModel):
    key: str
    ok: bool
    rows: int = 0
    modality: str | None = None
    detail: str = ""


class Fetcher(Protocol):
    async def get(self, url: str) -> httpx.Response: ...


class _Text(HTMLParser):
    SKIP = {"script", "style", "noscript", "nav", "header", "footer", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self.SKIP:
            self._skip += 1
        self._in_title = tag == "title"

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_text(html: str) -> tuple[str, str]:
    p = _Text()
    p.feed(html)
    return p.title.strip(), re.sub(r"\s+", " ", " ".join(p.parts)).strip()


def chunk_words(text: str, window: int = WINDOW, overlap: int = OVERLAP) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = window - overlap
    return [" ".join(words[i:i + window]) for i in range(0, max(len(words) - overlap, 1), step)]


def openalex_abstract(inverted: dict[str, list[int]] | None) -> str:
    if not inverted:
        return ""
    positions = sorted((pos, word) for word, poss in inverted.items() for pos in poss)
    return " ".join(word for _, word in positions)


def pdf_pages(data: bytes) -> list[Page]:
    reader = PdfReader(io.BytesIO(data))
    return [Page(page=i + 1, text=(pg.extract_text() or "")) for i, pg in enumerate(reader.pages)]


def is_pdf(resp: httpx.Response) -> bool:
    return "pdf" in resp.headers.get("content-type", "") or resp.content[:5] == b"%PDF-"


async def fetch_url(http: Fetcher, url: str) -> Document:
    m = re.match(r"^https://github\.com/([^/]+)/([^/#?]+)/?$", url)
    if m:
        resp = await http.get(f"https://raw.githubusercontent.com/{m.group(1)}/{m.group(2)}/HEAD/README.md")
        resp.raise_for_status()
        return Document(title=f"{m.group(1)}/{m.group(2)} README", pages=[Page(None, resp.text)], url=url)
    resp = await http.get(url)
    resp.raise_for_status()
    if is_pdf(resp):
        return Document(title=url.rsplit("/", 1)[-1], pages=pdf_pages(resp.content), url=url)
    title, text = html_text(resp.text)
    return Document(title=title or url, pages=[Page(None, text)], url=url)


async def fetch_doi(http: Fetcher, doi: str) -> Document:
    resp = await http.get(f"https://api.openalex.org/works/doi:{doi}")
    resp.raise_for_status()
    work = resp.json()
    title = work.get("display_name") or doi
    year = work.get("publication_year")
    best = work.get("best_oa_location") or {}
    for pdf_url in [best.get("pdf_url")] + [loc.get("pdf_url") for loc in work.get("locations") or []]:
        if not pdf_url:
            continue
        try:
            pdf = await http.get(pdf_url)
            if pdf.status_code == 200 and is_pdf(pdf):
                return Document(title=title, pages=pdf_pages(pdf.content), year=year, doi=doi, url=pdf_url)
        except httpx.HTTPError:
            continue
    abstract = openalex_abstract(work.get("abstract_inverted_index"))
    if not abstract:
        raise ValueError("no open-access full text and no abstract in OpenAlex")
    return Document(title=title, pages=[Page(None, abstract)], modality="abstract", year=year, doi=doi,
                    notes=["abstract only: no open-access full text"])


async def fetch_source(http: Fetcher, src: Source) -> Document:
    if src.url:
        return await fetch_url(http, src.url)
    if src.doi:
        return await fetch_doi(http, src.doi)
    raise ValueError("source has neither url nor doi")


def rows_for(
    src: Source, doc: Document, vectors: list[list[float]], chunks: list[tuple[int | None, str]]
) -> list[ItemRow]:
    return [
        ItemRow(id=f"{src.key}#{n}", modality=doc.modality, vector=vec, title=doc.title, text=text, year=doc.year,
                doi=doc.doi, url=doc.url or src.url, shelf=src.shelf, page=page, kind="seed",
                extract_version=EXTRACT_VERSION)
        for n, ((page, text), vec) in enumerate(zip(chunks, vectors, strict=True))
    ]


async def ingest_source(http: Fetcher, embedder: DocumentEmbedder, store: Store, corpus: Corpus,
                        src: Source) -> SourceReport:
    try:
        doc = await fetch_source(http, src)
    except (httpx.HTTPError, ValueError) as exc:
        return SourceReport(key=src.key, ok=False, detail=f"gap: {type(exc).__name__}: {str(exc)[:200]}")
    chunks = [(p.page, c) for p in doc.pages for c in chunk_words(p.text)]
    if not chunks:
        return SourceReport(key=src.key, ok=False, detail="gap: fetched but no extractable text")
    try:
        vectors = await embedder.embed_documents([c for _, c in chunks])
    except (EmbedderError, httpx.HTTPError) as exc:
        return SourceReport(key=src.key, ok=False, detail=f"gap: embedding failed: {type(exc).__name__}: {exc}"[:300])
    rows = rows_for(src, doc, vectors, chunks)
    await store.upsert(AddItemsRequest(corpus=corpus, source_key=src.key, shelf=src.shelf, rows=rows))
    return SourceReport(key=src.key, ok=True, rows=len(rows), modality=doc.modality,
                        detail="; ".join(doc.notes) or f"{len(doc.pages)} pages")


async def ingest_config(
    cfg: EpochConfig, http: Fetcher, embedder: DocumentEmbedder, store: Store
) -> list[SourceReport]:
    return [await ingest_source(http, embedder, store, cfg.corpus, src) for src in cfg.sources]


async def _main(path: Path) -> int:
    settings = Settings.from_env()
    embedder = build_embedder(settings)
    if embedder is None:
        print("EMBEDDER_URL is not set", file=sys.stderr)
        return 2
    store = build_store(settings)
    cfg = load_config(path)
    async with httpx.AsyncClient(timeout=60, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as http:
        reports = await ingest_config(cfg, http, embedder, store)
    print(json.dumps([r.model_dump() for r in reports], indent=1))
    return 0 if any(r.ok for r in reports) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    sys.exit(asyncio.run(_main(parser.parse_args().config)))


if __name__ == "__main__":
    main()
