"""Pydantic types shared by the HTTP API, the store, and the agents.

Only these objects cross an agent boundary. A later agent sees the model, never a raw transcript.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Corpus = Literal["negative-energy", "quantum"]
Modality = Literal["chunk", "abstract", "figure", "transcript", "frame"]
TEXT_MODALITIES: frozenset[str] = frozenset({"chunk", "abstract", "transcript"})
VISUAL_MODALITIES: frozenset[str] = frozenset({"figure", "frame"})
VECTOR_DIM = 768


def utcnow() -> datetime:
    return datetime.now(UTC)


# --------------------------------------------------------------------------- store rows


class ItemRow(BaseModel):
    """One row the ingest worker already embedded. The vector store never holds PDF or JPEG bytes."""

    id: str = Field(min_length=3, max_length=512)
    modality: Modality
    vector: list[float]
    title: str = ""
    text: str = Field(default="", description="Uniform BM25 field: chunk text, caption, or transcript line.")
    year: int | None = None
    doi: str | None = None
    url: str | None = None
    shelf: str | None = None
    layer: int | None = None
    page: int | None = None
    kind: str | None = None
    caption: str | None = None
    file: str | None = Field(default=None, description="Object-storage key for the PDF, crop, or frame.")
    authors: list[str] = Field(default_factory=list)
    cited_by: int | None = None
    video_id: str | None = None
    start_s: float | None = None
    end_s: float | None = None
    extract_version: str = "v1"

    @field_validator("vector")
    @classmethod
    def _dim(cls, v: list[float]) -> list[float]:
        if len(v) != VECTOR_DIM:
            raise ValueError(f"vector must have {VECTOR_DIM} dimensions, got {len(v)}")
        return v

    @model_validator(mode="after")
    def _uniform_text(self) -> ItemRow:
        if not self.text and self.caption:
            self.text = self.caption
        return self


class AddItemsRequest(BaseModel):
    corpus: Corpus
    source_key: str = Field(min_length=1, description="Paper key, or yt_{video id} for a video.")
    shelf: str | None = None
    rows: list[ItemRow] = Field(min_length=1)

    @model_validator(mode="after")
    def _ids_belong_to_source(self) -> AddItemsRequest:
        prefix = f"{self.source_key}#"
        bad = [r.id for r in self.rows if not r.id.startswith(prefix)]
        if bad:
            raise ValueError(f"row ids must start with {prefix!r}: {bad[:3]}")
        if len({r.id for r in self.rows}) != len(self.rows):
            raise ValueError("duplicate row ids in one request")
        return self


class AddItemsResponse(BaseModel):
    corpus: Corpus
    namespace: str
    ids: list[str]
    batches: int


class SearchFilters(BaseModel):
    modality: list[Modality] | None = None
    shelf: list[str] | None = None
    layer: list[int] | None = None
    year_min: int | None = None
    year_max: int | None = None
    key: str | None = None
    video_id: str | None = None
    page_min: int | None = None
    page_max: int | None = None
    start_s_min: float | None = None
    start_s_max: float | None = None


class SearchRequest(BaseModel):
    corpus: Corpus
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=12, ge=1, le=100)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    visual: bool = Field(default=False, description="Rescore figures and frames: text cosine + 4 x image cosine.")


class Hit(BaseModel):
    id: str
    corpus: Corpus
    modality: Modality
    score: float
    title: str
    year: int | None = None
    citation: str  # DOI, arXiv id, or video URL
    locator: str  # page or "t=30s"
    quote: str = Field(max_length=800)


class SearchResponse(BaseModel):
    corpus: Corpus
    namespace: str
    hits: list[Hit]
    vector_leg: bool
    took_ms: float


class ItemRecord(BaseModel):
    id: str
    corpus: Corpus
    attributes: dict[str, object]
