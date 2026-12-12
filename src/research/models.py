"""Pydantic types shared by the HTTP API, the store, and the agents.

Only these objects cross an agent boundary. A later agent sees the model, never a raw transcript.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from research.match import HitMatch

Corpus = Literal["negative-energy", "quantum", "energy-grid", "world-models"]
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
    # Provenance, set by discovery (research.discovery); the bulk ingest worker may leave these empty.
    arxiv_id: str | None = None
    content_hash: str | None = None
    source: str | None = None
    license: str | None = None
    fetched_at: str | None = None
    requested_by: str | None = None
    discovery_run: str | None = None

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
    explain: bool = Field(default=False, description="Also score each returned hit's sentences against the query "
                                                     "(one embedding call for the returned hits only).")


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
    match: HitMatch | None = None  # why it ranked: scores, query-term spans, sentence similarity (search only)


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


# --------------------------------------------------------------------------- agent handoffs


class Budget(BaseModel):
    epoch_usd_cap: float
    day_usd_cap: float
    month_usd_cap: float
    epoch_usd_reserved: float
    epoch_usd_spent: float
    epochs_today: int
    epochs_per_day_cap: int | None = None


class EvidencePack(BaseModel):
    corpus: Corpus
    phenomenon: str
    support: list[Hit]
    contradict: list[Hit]
    context: list[Hit]
    gaps: list[str]

    def all_hits(self) -> list[Hit]:
        return [*self.support, *self.contradict, *self.context]

    def hit_ids(self) -> set[str]:
        return {h.id for h in self.all_hits()}


class InputParam(BaseModel):
    name: str
    unit: str
    value: float
    source_hit_ids: list[str]
    low: float | None = Field(default=None, description="Lowest plausible value, if the sources give a range.")
    high: float | None = Field(default=None, description="Highest plausible value, if the sources give a range.")

    @model_validator(mode="after")
    def _range(self) -> InputParam:
        if self.low is not None and self.high is not None and not self.low <= self.value <= self.high:
            raise ValueError(f"{self.name}: value must lie in [low, high]")
        return self


class MathClaim(BaseModel):
    kind: Literal["pure_math", "physics"]
    english: str
    lean_statement: str | None = None  # locked by the formalizer, not the prover
    status: Literal["unverified", "proved", "failed", "not_required"]

    @model_validator(mode="before")
    @classmethod
    def _default_status(cls, data: object) -> object:
        """Fill the one status a kind allows when the author wrote the generic one: a physics claim without Lean
        is not_required, a pure_math claim is never not_required (it starts unverified). World-models epoch
        20261212T000438Z-f25c8d spent $8 failing three solver replies on exactly these labels."""
        if isinstance(data, dict):
            kind, status = data.get("kind"), data.get("status")
            if kind == "physics" and status == "unverified" and not data.get("lean_statement"):
                data = {**data, "status": "not_required"}
            elif kind == "pure_math" and status == "not_required":
                data = {**data, "status": "unverified"}
        return data

    @model_validator(mode="after")
    def _kind_status(self) -> MathClaim:
        if self.kind == "physics":
            if self.status != "not_required" or self.lean_statement is not None:
                raise ValueError("physics claims are checked by the notebook: status not_required, no Lean")
        elif self.status == "not_required":
            raise ValueError("a pure_math claim cannot be not_required")
        if self.status in ("proved", "failed") and not self.lean_statement:
            raise ValueError("proved or failed requires a locked lean_statement")
        return self


class MechanismCard(BaseModel):
    corpus: Corpus
    phenomenon: str
    refused: bool
    statement: str
    # Empty by default: a refusal has none of these, and a model that leaves an empty list out of a
    # long card should not cost a repair call (epoch 20261209T163259Z-8f63fa failed three times that way).
    steps: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    supported_by: list[str] = Field(default_factory=list)  # hit ids
    ruled_out_by: list[str] = Field(default_factory=list)
    falsifier: str = ""
    math_claims: list[MathClaim] = Field(default_factory=list)
    inputs: list[InputParam] = Field(default_factory=list)  # values the notebook is allowed to see
    predictions: dict[str, float] = Field(default_factory=dict)  # hidden from the modeling agent
    prediction_units: dict[str, str] = Field(default_factory=dict)
    confidence: Literal["high", "low", "none"]
    not_tested: list[str] = Field(default_factory=list, max_length=20,
                                  description="What this card asserts or assumes that no step of the epoch tests.")

    @model_validator(mode="after")
    def _refusal_shape(self) -> MechanismCard:
        if self.refused:
            if self.confidence != "none" or self.predictions or self.math_claims or self.prediction_units:
                raise ValueError("a refused card has confidence none, no predictions, and no math claims")
        elif set(self.predictions) != set(self.prediction_units):
            raise ValueError("every prediction needs a unit, and every unit a prediction")
        elif not self.falsifier.strip():
            raise ValueError("a mechanism card (refused false) needs a falsifier")
        return self


FidelityState = Literal["off", "passed", "failed", "not_run"]


class LeanClaimCheck(BaseModel):
    """What the runner checked for one locked statement. ``statement_sha256`` is taken when the gate
    builds the file, so a statement that changes afterwards no longer matches its proof."""

    name: str
    statement_sha256: str
    challenge: str  # Challenge.lean, written by the runner from the locked statement
    kernel: bool  # `lake env lean` accepted the file and #print axioms is inside the allowlist
    comparator: FidelityState = "off"
    second_kernel: FidelityState = "off"
    detail: str = Field(default="", max_length=600)


class LeanResult(BaseModel):
    required: bool
    files: list[str]
    ok: bool
    log_excerpt: str = Field(max_length=2000)
    claims: list[LeanClaimCheck] = Field(default_factory=list)


class NullModelResult(BaseModel):
    """Negative control: the notebook reruns on random inputs. A prediction that random inputs also
    reproduce is not evidence for the mechanism. ``p_value = (1 + reproduced) / (1 + valid)``."""

    runs: int
    valid: int
    reproduced: int
    p_value: float | None
    alpha: float
    passed: bool
    seed: int
    detail: str = Field(default="", max_length=600)


class ModelRun(BaseModel):
    required: bool
    notebook: str
    library: str
    predicted: dict[str, float]
    observed: dict[str, float | None]
    matched: bool
    log_excerpt: str = Field(max_length=2000)
    perturbation_moved: bool | None = None
    null_model: NullModelResult | None = None


class ProductPath(BaseModel):
    refused: bool
    artifact: str
    already_exists: list[str]
    next_experiment: str
    claims_refused: list[str]
    who_it_is_for: str
    risks: list[str]


class Lesson(BaseModel):
    epoch_id: str
    corpus: Corpus
    text: str  # one paragraph, stored in agent-memory
    prompt_version: int
    created_at: datetime = Field(default_factory=utcnow)
    expires_at: datetime


class ReviewProposal(BaseModel):
    epoch_id: str
    passed: list[str]
    failed: list[str]
    prompt_edits: dict[str, str]  # filename -> new body
    tool_notes: list[str]
    code_notes: list[str]  # commentary only; not applied in phase one
    adopt: bool


# --------------------------------------------------------------------------- lab handoffs
# None of these types can carry a cap value: caps live only in config/caps.toml.

Verdict = Literal["accept", "minor", "major", "reject"]
APPROVING_VERDICTS: frozenset[str] = frozenset({"accept", "minor"})
Artifact = Literal["card", "work"]  # work = the blinded notebook plus the product path
# "parked" is never the PI's choice: the runner turns a kill into it while the corpus's core crawl is incomplete.
Decision = Literal["continue", "kill", "ship-candidate", "parked"]


class Agenda(BaseModel):
    """The PI's plan for one epoch, inside the phenomenon Illya queued."""

    corpus: Corpus
    phenomenon: str
    question: str = Field(min_length=3, max_length=2000)
    rationale: str = Field(default="", max_length=2000)
    worth_continuing: bool = False  # spend the Fable escalation on a card rejected after revision
    critical_claims: list[str] = Field(default_factory=list, max_length=5)


class Objection(BaseModel):
    target: str = Field(min_length=1, max_length=512, description="'step:N' (0-based) or an evidence hit id")
    text: str = Field(min_length=1, max_length=2000)


class RefereeReply(BaseModel):
    """What a validator model returns. Validators cannot edit the artifact."""

    verdict: Verdict
    objections: list[Objection] = Field(default_factory=list, max_length=20)
    summary: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def _blocking_needs_reasons(self) -> RefereeReply:
        if self.verdict not in APPROVING_VERDICTS and not self.objections:
            raise ValueError("a major or reject verdict needs at least one objection")
        return self


class RefereeReport(RefereeReply):
    artifact: Artifact
    referee: str  # routing role
    model: str
    family: str | None
    author_model: str
    author_family: str | None
    round: int = 1


class EpochDecision(BaseModel):
    decision: Decision
    rationale: str = Field(min_length=1, max_length=3000)
    critical_claims: list[str] = Field(default_factory=list, max_length=5)


class FacultyReading(BaseModel):
    """The independent reader's audit of the whole epoch."""

    approve: bool
    findings: list[str] = Field(default_factory=list, max_length=20)
    rubber_stamps: list[str] = Field(default_factory=list, max_length=10,
                                     description="referee reports that approved without real checks")


class ArtifactJudgement(BaseModel):
    artifact: Artifact
    author_family: str | None
    approved: bool
    approved_by: list[str]
    vetoed_by: list[str]
    reason: str


class FacultyVerdict(BaseModel):
    epoch_id: str
    counts: bool  # the PI's decision stands only if this is true
    ships: bool
    needs_owner: bool = False  # members split on a ship candidate: Illya decides, never Fable
    decision: Decision | None = None
    judgements: list[ArtifactJudgement] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)


class CoreProgress(BaseModel):
    """How far a corpus's bulk crawl has processed its core (hop 0) papers."""

    corpus: str
    done: int
    total: int

    @property
    def complete(self) -> bool:
        return self.total > 0 and self.done >= self.total

    def line(self) -> str:
        return f"{self.done:,} of {self.total:,} core papers ({100 * self.done // max(self.total, 1)}%)"


class LabRecord(BaseModel):
    """What the lab tiers added to one epoch."""

    agenda: Agenda | None = None
    referees: list[RefereeReport] = Field(default_factory=list)
    decision: EpochDecision | None = None
    parked_at: CoreProgress | None = None  # the core crawl when a kill was parked
    authors: dict[str, str] = Field(default_factory=dict)  # artifact -> author model
    escalations: list[str] = Field(default_factory=list)
    lean_batch_queued: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
