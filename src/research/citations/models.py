"""Citation report types. A report is computed by the runner; no model sets ``passed``."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from research.models import utcnow

CHECKER_VERSION = 3  # 2: abstract ids ({key}#a) are well formed; 3: arXiv DataCite DOIs resolve (#64)

ArtifactKind = Literal["pack", "card", "path", "referee", "agenda", "decision", "chat", "epoch"]
Relation = Literal["supports", "contradicts", "context"]
SupportLabel = Literal["supports", "partial", "contradicts", "irrelevant"]
Severity = Literal["block", "warn"]
IssueCode = Literal[
    "uncited",                # a claim-bearing statement with no citation
    "unknown_id",             # an id that is not a well-formed evidence id
    "not_in_store",           # the id has no row in Turbopuffer
    "not_in_manifest",        # the row's source is not in the raw-file manifest
    "identifier_not_found",   # the DOI or arXiv id does not resolve
    "identifier_pending",     # the DOI or arXiv id could not be checked yet (rate limit, offline)
    "quote_mismatch",         # quoted text is not in the stored chunk
    "not_given",              # cites a source the author was never given
    "unsupported",            # the cited passage does not support the claim
    "contradicted",           # the cited passage contradicts the claim
    "partial",                # the cited passage supports only part of the claim
    "unjudged",               # the support check could not run (budget, error)
]
IdentifierStatus = Literal["resolved", "not_found", "pending", "none"]


class Issue(BaseModel):
    code: IssueCode
    severity: Severity
    detail: str = Field(default="", max_length=1000)
    evidence_id: str | None = None


class SupportVerdict(BaseModel):
    """One judged claim: the cheap tier's label, and the validator's when it was escalated."""

    label: SupportLabel
    reason: str = Field(default="", max_length=600)
    model: str
    escalated_from: SupportLabel | None = None
    first_model: str | None = None


class ClaimCheck(BaseModel):
    claim_id: str  # e.g. "card.step:2", "chat:m-0193..."
    text: str = Field(max_length=4000)
    citations: list[str] = Field(default_factory=list)
    relation: Relation = "supports"
    inherited: bool = False  # cites the artifact-level list, not ids written in the statement
    support: SupportVerdict | None = None
    issues: list[Issue] = Field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(i.severity == "block" for i in self.issues)


class SourceCheck(BaseModel):
    evidence_id: str
    corpus: str | None = None
    source_key: str = ""
    in_store: bool = False
    in_manifest: bool = False
    identifier: str | None = None  # "doi:10..." or "arxiv:2401.01234"
    identifier_status: IdentifierStatus = "none"
    title: str = ""
    year: int | None = None
    authors: list[str] = Field(default_factory=list)
    url: str | None = None
    locator: str = ""


class CitationReport(BaseModel):
    report_id: str
    artifact_kind: ArtifactKind
    artifact_key: str  # "{epoch_id}:card", "room:{conversation_id}", ...
    artifact_sha256: str
    epoch_id: str | None = None
    conversation_id: str | None = None
    checker_version: int = CHECKER_VERSION
    created_at: datetime = Field(default_factory=utcnow)
    judge: Literal["on", "off"] = "off"
    passed: bool = False
    claims: list[ClaimCheck] = Field(default_factory=list)
    sources: list[SourceCheck] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)  # artifact-level, not tied to one claim
    parts: list[str] = Field(default_factory=list)  # report ids aggregated into an epoch report
    cost_usd: float = 0.0

    def all_issues(self) -> list[Issue]:
        return [*self.issues, *(i for c in self.claims for i in c.issues)]

    def blocking(self) -> list[Issue]:
        return [i for i in self.all_issues() if i.severity == "block"]

    def flagged(self) -> list[ClaimCheck]:
        return [c for c in self.claims if c.issues]

    def summary(self) -> str:
        blocks = self.blocking()
        warns = len(self.all_issues()) - len(blocks)
        codes = sorted({i.code for i in blocks})
        return (f"{len(self.claims)} claims, {len(self.sources)} sources; {len(blocks)} blocking"
                + (f" ({', '.join(codes)})" if codes else "") + f", {warns} warnings; judge {self.judge}")


class FlaggedClaim(BaseModel):
    """One row of the dashboard panel."""

    report_id: str
    artifact_kind: ArtifactKind
    artifact_key: str
    epoch_id: str | None
    conversation_id: str | None
    created_at: datetime
    claim_id: str
    text: str
    citations: list[str]
    support: SupportLabel | None
    codes: list[IssueCode]
    blocking: bool
