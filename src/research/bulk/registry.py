"""Document registry: one row per indexed document, from every writer (seed ingest, discovery, bulk).

``Store.upsert`` records each source it writes, so the Library lists everything in Turbopuffer without
scanning namespaces. Bulk ingest adds hop, OA status, raw-object links, and the 'wanted' status for papers
whose full text could not be legitimately retrieved. SQLite in WAL mode: the API and the bulk runner are
separate processes on one machine.
"""

from __future__ import annotations

import base64
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

Status = Literal["indexed", "wanted", "failed"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    corpus TEXT NOT NULL, doc_id TEXT NOT NULL,
    title TEXT, year INTEGER, doi TEXT, url TEXT, authors TEXT, venue TEXT,
    kind TEXT, hop INTEGER, status TEXT NOT NULL DEFAULT 'indexed', modality TEXT, rows INTEGER DEFAULT 0,
    license TEXT, oa_status TEXT, abstract TEXT, openalex_id TEXT, cited_by INTEGER, source_url TEXT,
    raw_key TEXT, raw_sha256 TEXT, raw_size INTEGER, raw_content_type TEXT,
    cited_by_kept INTEGER DEFAULT 0, ingested_at TEXT, fulltext_source TEXT,
    PRIMARY KEY (corpus, doc_id)
);
CREATE INDEX IF NOT EXISTS documents_doi ON documents (corpus, doi);
CREATE INDEX IF NOT EXISTS documents_status ON documents (corpus, status, hop);
"""
_ADDED_COLUMNS = {"fulltext_source": "TEXT"}


class RawRef(BaseModel):
    key: str
    sha256: str
    size: int
    content_type: str


class DocumentSummary(BaseModel):
    doc_id: str
    corpus: str
    title: str | None = None
    year: int | None = None
    doi: str | None = None
    url: str | None = None
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    kind: str | None = None
    hop: int | None = None
    status: Status = "indexed"
    modality: str | None = None
    rows: int = 0
    license: str | None = None
    oa_status: str | None = None
    raw: RawRef | None = None
    ingested_at: str | None = None


class DocumentRecord(DocumentSummary):
    abstract: str | None = None
    openalex_id: str | None = None
    cited_by: int | None = None
    source_url: str | None = None
    fulltext_source: str | None = None  # which fetcher source found source_url (openalex, unpaywall:repository, osti)
    cited_by_kept: int = 0


class DocumentPage(BaseModel):
    items: list[DocumentSummary]
    next_cursor: str | None
    total: int


class WantedItem(BaseModel):
    doc_id: str
    doi: str | None
    title: str | None
    year: int | None
    hop: int | None
    cited_by_kept: int
    url: str | None


class WantedPage(BaseModel):
    items: list[WantedItem]
    next_cursor: str | None
    total: int


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    d = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if d.startswith(prefix):
            d = d[len(prefix):]
    return d or None


def _encode(cursor: str) -> str:
    return base64.urlsafe_b64encode(cursor.encode()).decode()


def _decode(cursor: str | None) -> str | None:
    if not cursor:
        return None
    try:
        return base64.urlsafe_b64decode(cursor.encode()).decode()
    except ValueError:
        return None


FIELDS = [
    "title", "year", "doi", "url", "authors", "venue", "kind", "hop", "status", "modality", "rows", "license",
    "oa_status", "abstract", "openalex_id", "cited_by", "source_url", "raw_key", "raw_sha256", "raw_size",
    "raw_content_type", "cited_by_kept", "ingested_at", "fulltext_source",
]


class DocRegistry:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)
            have = {r[1] for r in self._db.execute("PRAGMA table_info(documents)")}
            for col, typ in _ADDED_COLUMNS.items():
                if col not in have:
                    self._db.execute(f"ALTER TABLE documents ADD COLUMN {col} {typ}")
            self._db.commit()

    def close(self) -> None:
        self._db.close()

    # ------------------------------------------------------------------ writes

    def upsert(self, corpus: str, doc_id: str, **fields: Any) -> None:
        """Insert or update; fields not given keep their stored value."""
        fields = {k: v for k, v in fields.items() if k in FIELDS}
        if "authors" in fields and not isinstance(fields["authors"], str):
            fields["authors"] = json.dumps(list(fields["authors"] or [])[:50])
        if "doi" in fields:
            fields["doi"] = normalize_doi(fields["doi"])
        cols = ["corpus", "doc_id", *fields]
        updates = ", ".join(f"{k} = excluded.{k}" for k in fields) or "doc_id = excluded.doc_id"
        sql = (f"INSERT INTO documents ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)}) "  # noqa: S608
               f"ON CONFLICT (corpus, doc_id) DO UPDATE SET {updates}")
        with self._lock:
            self._db.execute(sql, [corpus, doc_id, *fields.values()])
            self._db.commit()

    def record_upsert(self, corpus: str, source_key: str, rows: list[dict[str, Any]]) -> None:
        """Called by ``Store.upsert`` for every source it writes."""
        if not rows:
            return
        first = next((r for r in rows if r.get("modality") == "abstract"), rows[0])
        modality = "chunk" if any(r.get("modality") == "chunk" for r in rows) else first.get("modality")
        self.upsert(
            corpus, source_key,
            title=first.get("title") or None, year=first.get("year"), doi=first.get("doi"),
            url=first.get("url"), authors=first.get("authors") or [], kind=first.get("kind"),
            modality=modality, rows=len(rows), license=first.get("license"),
            ingested_at=first.get("ingested_at"),
            **({"raw_key": first["file"]} if first.get("file") else {}),
            **({"abstract": first["text"]} if first.get("modality") == "abstract" else {}),
        )

    # ------------------------------------------------------------------ reads

    @staticmethod
    def _summary(row: sqlite3.Row, cls: type[DocumentSummary] = DocumentSummary) -> DocumentSummary:
        d = dict(row)
        raw = None
        if d.get("raw_key"):
            raw = RawRef(key=d["raw_key"], sha256=d.get("raw_sha256") or "", size=d.get("raw_size") or 0,
                         content_type=d.get("raw_content_type") or "application/octet-stream")
        d["authors"] = json.loads(d["authors"]) if d.get("authors") else []
        d["raw"] = raw
        d["rows"] = d.get("rows") or 0
        d["cited_by_kept"] = d.get("cited_by_kept") or 0
        return cls.model_validate({k: v for k, v in d.items() if k in cls.model_fields})

    def get(self, corpus: str | None, doc_id: str) -> DocumentRecord | None:
        """One document; with ``corpus=None`` the first corpus that has this id."""
        sql = "SELECT * FROM documents WHERE doc_id = ?" + (" AND corpus = ?" if corpus else "") + " ORDER BY corpus"  # noqa: S608
        with self._lock:
            row = self._db.execute(sql, (doc_id, corpus) if corpus else (doc_id,)).fetchone()
        return self._summary(row, DocumentRecord) if row else None  # type: ignore[return-value]

    def find_by_doi(self, corpus: str, doi: str | None) -> str | None:
        d = normalize_doi(doi)
        if not d:
            return None
        with self._lock:
            row = self._db.execute("SELECT doc_id FROM documents WHERE corpus = ? AND doi = ? LIMIT 1",
                                   (corpus, d)).fetchone()
        return row["doc_id"] if row else None

    def list(self, corpus: str | None, *, q: str | None = None, kind: str | None = None, hop: int | None = None,
             status: str | None = None, has_raw: bool | None = None, license: str | None = None,
             limit: int = 50, cursor: str | None = None) -> DocumentPage:
        """Keyset paging ordered by (corpus, doc_id). ``corpus=None`` spans every corpus."""
        where: list[str] = []
        args: list = []
        if corpus:
            where.append("corpus = ?")
            args.append(corpus)
        if q:
            where.append("(title LIKE ? OR doi LIKE ? OR doc_id LIKE ?)")
            args += [f"%{q}%"] * 3
        for col, val in (("kind", kind), ("hop", hop), ("status", status), ("license", license)):
            if val is not None:
                where.append(f"{col} = ?")
                args.append(val)
        if has_raw is not None:
            where.append("raw_key IS NOT NULL" if has_raw else "raw_key IS NULL")
        clause = " AND ".join(where) or "1 = 1"
        after = _decode(cursor)
        limit = min(max(limit, 1), 200)
        with self._lock:
            total = self._db.execute(f"SELECT COUNT(*) FROM documents WHERE {clause}", args).fetchone()[0]  # noqa: S608
            page_clause, page_args = clause, list(args)
            if after and "\x1f" in after:
                after_corpus, after_id = after.split("\x1f", 1)
                page_clause += " AND (corpus > ? OR (corpus = ? AND doc_id > ?))"
                page_args += [after_corpus, after_corpus, after_id]
            rows = self._db.execute(
                f"SELECT * FROM documents WHERE {page_clause} ORDER BY corpus, doc_id LIMIT ?",  # noqa: S608
                [*page_args, limit + 1]).fetchall()
        items = [self._summary(r) for r in rows[:limit]]
        nxt = _encode(f"{items[-1].corpus}\x1f{items[-1].doc_id}") if len(rows) > limit and items else None
        return DocumentPage(items=items, next_cursor=nxt, total=total)

    def wanted(self, corpus: str | None, *, hop: int | None = None, limit: int = 50,
               cursor: str | None = None) -> WantedPage:
        page = self.list(corpus, status="wanted", hop=hop, limit=limit, cursor=cursor)
        items = []
        for s in page.items:
            rec = self.get(s.corpus, s.doc_id)
            items.append(WantedItem(doc_id=s.doc_id, doi=s.doi, title=s.title, year=s.year, hop=s.hop,
                                    cited_by_kept=rec.cited_by_kept if rec else 0, url=s.url))
        return WantedPage(items=items, next_cursor=page.next_cursor, total=page.total)

    def is_empty(self) -> bool:
        with self._lock:
            return self._db.execute("SELECT 1 FROM documents LIMIT 1").fetchone() is None

    def counts(self, corpus: str) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute("SELECT status, COUNT(*) FROM documents WHERE corpus = ? GROUP BY status",
                                    (corpus,)).fetchall()
        return {r[0]: r[1] for r in rows}
