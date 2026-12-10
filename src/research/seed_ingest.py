"""Ingest an epoch config's seed sources into its corpus.

Small and deliberate: it handles the handful of named sources in ``epochs/*.toml``, not a crawl
(the discovery service is the general path). Per source:

* a PDF URL -> pages via pypdf (BSD; PyMuPDF stays out, it is AGPL)
* an HTML page -> visible text
* a GitHub repository URL -> its README
* a DOI -> OpenAlex metadata; the open-access PDF when one exists, otherwise the abstract
* a local Markdown file (a reference pack's data card) -> one page per ``## `` section

Text is chunked into 300-word windows with 50 words of overlap, embedded with the
``search_document:`` prefix, and upserted by id (``{key}#{n}``), so re-running replaces rows.
Each source is recorded in the citations manifest as it is written, as the API process does.
Anything that cannot be fetched becomes a gap line in the report, never invented text.

    deploy/run-with-env.sh ~/.config/research/service.env -- research-seed-ingest epochs/grid-stability-001.toml
    deploy/run-with-env.sh ~/.config/research/service.env -- research-seed-ingest --pack energy-grid [--only k1,k2]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol

import httpx
from pydantic import BaseModel
from pypdf import PdfReader

from research.citations import manifest
from research.citations.db import CitationDB
from research.citations.settings import CitationSettings
from research.config import Settings
from research.embedder import DocumentEmbedder, EmbedderError
from research.epoch_configs import EPOCHS_DIR, EpochConfig, Source, load_config
from research.models import AddItemsRequest, Corpus, ItemRow
from research.refdata import pack_for
from research.runtime import build_embedder, build_store
from research.store import Store

REPO_ROOT = EPOCHS_DIR.parent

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


def valid_text(text: str) -> str:
    """Join UTF-16 surrogate pairs and replace lone surrogates; pypdf emits them for math alphanumerics, and the
    embedder's JSON body cannot encode them."""
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def pdf_pages(data: bytes) -> list[Page]:
    reader = PdfReader(io.BytesIO(data))
    return [Page(page=i + 1, text=valid_text(pg.extract_text() or "")) for i, pg in enumerate(reader.pages)]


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


def read_markdown(src: Source) -> Document:
    path = Path(src.path or "")
    path = path if path.is_absolute() else REPO_ROOT / path
    text = path.read_text()
    heading = re.search(r"^# (.+)$", text, re.M)
    sections = [s.strip() for s in re.split(r"^(?=## )", text, flags=re.M) if s.strip()]
    pages = [Page(None, re.sub(r"[`*]", "", s)) for s in sections if not re.fullmatch(r"# [^\n]*", s)]
    return Document(title=src.title or (heading.group(1).strip() if heading else src.key), pages=pages,
                    url=src.url, notes=[f"local file, {len(pages)} sections"])


async def fetch_source(http: Fetcher, src: Source) -> Document:
    if src.path:
        return read_markdown(src)
    if src.url:
        doc = await fetch_url(http, src.url)
    elif src.doi:
        doc = await fetch_doi(http, src.doi)
    else:
        raise ValueError("source has neither url, doi, nor path")
    if src.title:
        doc.title = src.title
    return doc


def rows_for(
    src: Source, doc: Document, vectors: list[list[float]], chunks: list[tuple[int | None, str]]
) -> list[ItemRow]:
    digest = hashlib.sha256("\n".join(p.text for p in doc.pages).encode()).hexdigest()
    fetched = datetime.now(UTC).isoformat()
    origin = f"repo:{src.path}" if src.path else "seed"
    return [
        ItemRow(id=f"{src.key}#{n}", modality=doc.modality, vector=vec, title=doc.title, text=text, year=doc.year,
                doi=doc.doi, url=doc.url or src.url, shelf=src.shelf, page=page, kind="seed",
                extract_version=EXTRACT_VERSION, license=src.license, content_hash=digest, source=origin,
                fetched_at=fetched)
        for n, ((page, text), vec) in enumerate(zip(chunks, vectors, strict=True))
    ]


async def ingest_source(http: Fetcher, embedder: DocumentEmbedder, store: Store, corpus: Corpus,
                        src: Source) -> SourceReport:
    try:
        doc = await fetch_source(http, src)
    except (httpx.HTTPError, ValueError, OSError) as exc:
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
    cfg: EpochConfig, http: Fetcher, embedder: DocumentEmbedder, store: Store, only: set[str] | None = None
) -> list[SourceReport]:
    return [await ingest_source(http, embedder, store, cfg.corpus, src) for src in cfg.sources
            if only is None or src.key in only]


def pack_config(corpus: str) -> EpochConfig:
    """A reference pack's ingestable sources as a config (data-card paths resolved against the pack root)."""
    pack = pack_for(corpus)
    if pack is None:
        raise ValueError(f"no reference pack for corpus {corpus!r}")
    sources = [Source(key=s.key, shelf=s.shelf, url=s.url, title=s.title, license=s.license,
                      path=str(pack.root / s.path) if s.path else None)
               for s in pack.sources() if s.ingest]
    return EpochConfig(name=f"pack-{corpus}", corpus=corpus, title=f"{corpus} reference pack",
                       phenomenon="reference pack", sources=sources)


async def dry_run(cfg: EpochConfig, http: Fetcher, only: set[str] | None) -> list[SourceReport]:
    """Fetch and chunk only: no embedding, no writes."""
    out = []
    for src in cfg.sources:
        if only is not None and src.key not in only:
            continue
        try:
            doc = await fetch_source(http, src)
        except (httpx.HTTPError, ValueError, OSError) as exc:
            out.append(SourceReport(key=src.key, ok=False, detail=f"gap: {type(exc).__name__}: {str(exc)[:200]}"))
            continue
        n = sum(len(chunk_words(p.text)) for p in doc.pages)
        out.append(SourceReport(key=src.key, ok=n > 0, rows=n, modality=doc.modality,
                                detail=f"{doc.title[:80]}; {len(doc.pages)} pages"))
    return out


async def _main(args: argparse.Namespace) -> int:
    if (args.config is None) == (args.pack is None):
        print("give an epoch config or --pack CORPUS", file=sys.stderr)
        return 2
    cfg = pack_config(args.pack) if args.pack else load_config(args.config)
    only = set(args.only.split(",")) if args.only else None
    headers = {"User-Agent": USER_AGENT}
    if args.dry_run:
        async with httpx.AsyncClient(timeout=120, follow_redirects=True, headers=headers) as http:
            reports = await dry_run(cfg, http, only)
        print(json.dumps([r.model_dump() for r in reports], indent=1))
        return 0 if all(r.ok for r in reports) else 1
    settings = Settings.from_env()
    embedder = build_embedder(settings)
    if embedder is None:
        print("EMBEDDER_URL is not set", file=sys.stderr)
        return 2
    store = build_store(settings)
    db = None
    if CitationSettings.load().enabled:
        db = await CitationDB(settings.state_dir / "citations.sqlite").open()
        store.add_upsert_listener(manifest.upsert_recorder(db))
    try:
        async with httpx.AsyncClient(timeout=120, follow_redirects=True, headers=headers) as http:
            reports = await ingest_config(cfg, http, embedder, store, only)
    finally:
        if db is not None:
            await db.close()
    print(json.dumps([r.model_dump() for r in reports], indent=1))
    return 0 if any(r.ok for r in reports) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, nargs="?", help="an epochs/*.toml file")
    parser.add_argument("--pack", help="ingest a reference pack's sources instead (corpus id, e.g. energy-grid)")
    parser.add_argument("--only", help="comma-separated source keys")
    parser.add_argument("--dry-run", action="store_true", help="fetch and chunk; no embedding, no writes")
    sys.exit(asyncio.run(_main(parser.parse_args())))


if __name__ == "__main__":
    main()
