"""Library and ingest wire types, fixed with the bulk-ingest worker (internal/library-api.md in the Project store).

Field names and shapes here are the contract; the dashboard reads exactly these.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Kind = Literal["seed", "discovered", "bulk"]
DocStatus = Literal["indexed", "wanted", "failed"]
JobStatus = Literal["queued", "running", "paused", "done", "failed", "capped"]
JobPhase = Literal["core", "hop1", "hop2", "fetch", "embed", "store"]


class RawInfo(BaseModel):
    key: str
    sha256: str | None = None
    size: int
    content_type: str


class DocumentSummary(BaseModel):
    doc_id: str
    corpus: str
    title: str
    year: int | None = None
    doi: str | None = None
    url: str | None = None
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    kind: Kind
    hop: int | None = None
    status: DocStatus = "indexed"
    modality: Literal["chunk", "abstract"]
    rows: int
    license: str | None = None
    oa_status: str | None = None
    raw: RawInfo | None = None
    ingested_at: str


class Chunk(BaseModel):
    id: str
    modality: str
    page: int | None = None
    text: str
    vector_dim: int
    vector: list[float] | None = None


class DocumentDetail(DocumentSummary):
    abstract: str | None = None
    openalex_id: str | None = None
    cited_by: int | None = None
    source_url: str | None = None
    fulltext_source: str | None = None
    chunks: list[Chunk] = Field(default_factory=list)


class DocumentPage(BaseModel):
    items: list[DocumentSummary]
    next_cursor: str | None = None
    total: int


class HopCounts(BaseModel):
    discovered: int = 0
    kept: int = 0
    pruned: int = 0
    fetched: int = 0
    wanted: int = 0
    embedded: int = 0
    stored: int = 0
    failed: int = 0
    duplicate: int = 0
    abstract: int = 0  # pruned papers indexed as an abstract row only


class JobSpend(BaseModel):
    modal_usd: float = 0.0
    turbopuffer_usd: float = 0.0
    openalex_usd: float = 0.0
    total_usd: float = 0.0
    cap_usd: float = 0.0
    cap_period: Literal["total", "day"] = "total"  # "day": cap_usd is a budget per ET day
    today_usd: float = 0.0
    day: str | None = None


class JobSummary(BaseModel):
    job_id: str
    name: str
    corpus: str
    status: JobStatus
    phase: JobPhase
    counts: dict[str, HopCounts] = Field(default_factory=dict)  # keyed by hop: "0", "1", "2"
    spend: JobSpend = Field(default_factory=JobSpend)
    started_at: str
    updated_at: str
    last_error: str | None = None


class WantedItem(BaseModel):
    doc_id: str
    doi: str | None = None
    title: str
    year: int | None = None
    hop: int | None = None
    cited_by_kept: int = 0
    url: str | None = None


class WantedPage(BaseModel):
    items: list[WantedItem]
    next_cursor: str | None = None
    total: int


class DocumentQuery(BaseModel):
    corpus: str | None = None
    q: str = ""
    kind: Kind | None = None
    hop: int | None = Field(default=None, ge=0, le=2)
    status: DocStatus | None = None
    has_raw: bool | None = None
    license: str | None = None
    limit: int = Field(default=50, ge=1, le=200)
    cursor: str | None = None
