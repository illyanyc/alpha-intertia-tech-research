"""Types for literature discovery: candidates from a source, the request an agent sends, the result."""

from __future__ import annotations

import hashlib
import re
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from research.models import Corpus

CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "discovery.toml"

SourceName = Literal["arxiv", "openalex", "semantic_scholar", "core"]
ALL_SOURCES: tuple[SourceName, ...] = ("arxiv", "openalex", "semantic_scholar", "core")

_ARXIV_VERSION = re.compile(r"v\d+$")
_ARXIV_DOI = re.compile(r"^10\.48550/arxiv\.(.+)$")
_WORDS = re.compile(r"[a-z0-9]+")


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    d = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if d.startswith(prefix):
            d = d[len(prefix):]
    return d or None


def normalize_arxiv(arxiv_id: str | None) -> str | None:
    if not arxiv_id:
        return None
    a = arxiv_id.strip()
    for prefix in ("https://arxiv.org/abs/", "http://arxiv.org/abs/", "arXiv:", "arxiv:"):
        if a.startswith(prefix):
            a = a[len(prefix):]
    return _ARXIV_VERSION.sub("", a) or None


def arxiv_from_doi(doi: str | None) -> str | None:
    m = _ARXIV_DOI.match(doi or "")
    return normalize_arxiv(m.group(1)) if m else None


def fold(text: str) -> str:
    return " ".join(_WORDS.findall(text.lower()))


def content_hash(title: str, abstract: str) -> str:
    return hashlib.sha256(f"{fold(title)}\n{fold(abstract)}".encode()).hexdigest()


class Candidate(BaseModel):
    """One work as a source describes it. Several candidates may describe the same work."""

    source: SourceName
    title: str
    abstract: str = ""
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    authors: list[str] = Field(default_factory=list)
    url: str | None = None
    pdf_url: str | None = None
    license: str | None = None
    cited_by: int | None = None

    @model_validator(mode="after")
    def _normalize(self) -> Candidate:
        self.doi = normalize_doi(self.doi)
        self.arxiv_id = normalize_arxiv(self.arxiv_id) or arxiv_from_doi(self.doi)
        self.license = self.license.lower() if self.license else None
        self.title = " ".join(self.title.split())
        self.abstract = " ".join(self.abstract.split())
        return self

    @property
    def source_key(self) -> str:
        """Stable paper key: the arXiv id, else the DOI, else the content hash."""
        if self.arxiv_id:
            return "arxiv_" + self.arxiv_id.replace("/", "_")
        if self.doi:
            return "doi_" + self.doi
        return "h_" + self.content_hash[:20]

    @property
    def content_hash(self) -> str:
        return content_hash(self.title, self.abstract)

    @property
    def title_key(self) -> str:
        return fold(self.title)


class DiscoverRequest(BaseModel):
    """What an agent, the CLI, or the dashboard asks for."""

    corpus: Corpus
    query: str = Field(min_length=3, max_length=300)
    max_results: int = Field(default=10, ge=1, le=25)
    sources: list[SourceName] | None = Field(default=None, description="Default: every configured source.")
    full_text: bool = Field(default=True, description="Fetch and chunk open-licensed PDFs; else abstracts only.")
    dry_run: bool = Field(default=False, description="Search, dedupe and admit, but write nothing.")


class AddedDoc(BaseModel):
    source_key: str
    title: str
    year: int | None
    source: str
    url: str | None
    license: str | None
    modality: Literal["chunk", "abstract"]
    rows: int


class SkippedDoc(BaseModel):
    title: str
    source_key: str
    reason: str


class DiscoverResult(BaseModel):
    run_id: str
    corpus: Corpus
    namespace: str
    query: str
    requested_by: str
    dry_run: bool
    added: list[AddedDoc] = Field(default_factory=list)
    skipped: list[SkippedDoc] = Field(default_factory=list)
    source_errors: dict[str, str] = Field(default_factory=dict)


class Limits(BaseModel):
    max_results_per_call: int = 25
    max_new_docs_per_call: int = 10
    calls_per_epoch: int = 3
    calls_per_day: int = 40
    new_docs_per_day: int = 200
    max_pdf_mb: float = 25
    max_chunks_per_doc: int = 120
    openalex_usd_per_day: float = 0.08


class AdmissionRule(BaseModel):
    shelf: str
    min_matches: int = 1
    year_min: int | None = None
    include: list[str]
    exclude: list[str] = Field(default_factory=list)


class LicensePolicy(BaseModel):
    full_text: list[str]


class DiscoveryConfig(BaseModel):
    limits: Limits = Field(default_factory=Limits)
    rate: dict[str, float]
    license: LicensePolicy
    admission: dict[str, AdmissionRule]

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> DiscoveryConfig:
        return cls.model_validate(tomllib.loads(path.read_text()))
