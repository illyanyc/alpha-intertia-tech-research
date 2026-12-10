"""Wire models shared by the control plane (API) and the execution workers."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from research.epoch import EpochSpec

CLOUD = "cloud"
WORKER_NAME = r"^[a-z0-9][a-z0-9-]{0,39}$"
JobStatus = Literal["queued", "leased", "done", "failed", "cancelled", "fallback"]


class WorkerStats(BaseModel):
    cpu_percent: float | None = None
    load_1m: float | None = None
    cpu_count: int | None = None
    ram_used_mb: int | None = None
    ram_total_mb: int | None = None


class Heartbeat(BaseModel):
    stats: WorkerStats = Field(default_factory=WorkerStats)
    git_rev: str = Field(default="unknown", max_length=64)
    platform: str = Field(default="", max_length=100)
    sandbox: str = Field(default="", max_length=40)
    lean: bool = False
    running: str | None = Field(default=None, max_length=100)


class WorkerView(BaseModel):
    id: str
    name: str
    created_at: datetime
    revoked: bool
    online: bool
    last_heartbeat: datetime | None
    heartbeat: Heartbeat | None = None


class JobView(BaseModel):
    id: str  # the epoch id
    target: str
    status: JobStatus
    worker_id: str | None
    attempts: int
    created_at: datetime
    updated_at: datetime
    lease_expires_at: datetime | None
    cancel_requested: bool = False
    error: str | None = None
    spec: EpochSpec


class ExecutionView(BaseModel):
    default_target: str
    fallback_to_cloud: bool
    targets: list[str]  # cloud plus every non-revoked worker
    workers: list[WorkerView]
    jobs: list[JobView]


class TargetUpdate(BaseModel):
    target: str = Field(min_length=1, max_length=40)


class RegistrationCodeRequest(BaseModel):
    name: str | None = Field(default=None, pattern=WORKER_NAME)


class RegistrationCode(BaseModel):
    code: str
    expires_in_s: float
    name: str | None = None


class RegisterRequest(BaseModel):
    code: str = Field(min_length=16, max_length=200)
    name: str = Field(pattern=WORKER_NAME)
    platform: str = Field(default="", max_length=100)


class RegisterResponse(BaseModel):
    worker_id: str
    name: str
    token: str


class Lease(BaseModel):
    """What a worker needs to run one epoch: the spec, and the control plane's config for it."""

    lease_id: str
    lease_s: float
    spec: EpochSpec
    routing: dict[str, Any]
    prices: dict[str, Any]
    namespaces: dict[str, str]  # corpus -> Turbopuffer namespace, so prompts name the same namespace
    git_rev: str
    citations: bool  # the control plane runs the citation agent, so the Citations gate is required
    lean_batch: bool


class Claim(BaseModel):
    lease: Lease | None = None


class Renewal(BaseModel):
    cancel: bool = False


class WorkerEvent(BaseModel):
    kind: str = Field(min_length=1, max_length=40)
    payload: dict[str, Any] = Field(default_factory=dict)


class ModelCall(BaseModel):
    role: str = Field(min_length=1, max_length=80)
    system: str = Field(max_length=400_000)
    user: str = Field(max_length=1_200_000)
    attempt: int = Field(default=1, ge=1, le=20)
    model: str | None = Field(default=None, max_length=200)
    epoch_cap: float | None = Field(default=None, ge=0)
    min_tokens: int | None = Field(default=None, ge=1, le=2_000_000)  # a repair retry's raised starting limit


class HoldRequest(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    usd: float = Field(ge=0)
    epoch_cap: float | None = Field(default=None, ge=0)


class ReservationRef(BaseModel):
    id: str = Field(min_length=1, max_length=64)


class MedianRequest(BaseModel):
    role: str = Field(min_length=1, max_length=80)
    model: str = Field(min_length=1, max_length=200)
    min_epochs: int = Field(default=10, ge=1)


class ItemRef(BaseModel):
    corpus: str
    id: str = Field(min_length=1, max_length=500)


class TypedObject(BaseModel):
    """A handoff object: its model name (a fixed list on the control plane) and its JSON."""

    type: str = Field(max_length=40)
    data: Any


class HandoffEvent(BaseModel):
    sender: str = Field(max_length=80)
    recipient: str = Field(max_length=80)
    obj: TypedObject


class DiscoverCall(BaseModel):
    arguments: dict[str, Any]
    requested_by: str = Field(max_length=120)


class RecordUpload(BaseModel):
    record: dict[str, Any]
    manifest: dict[str, Any]
    trace: dict[str, Any]
    notebook: str | None = Field(default=None, max_length=5_000_000)


class Finish(BaseModel):
    ok: bool
    error: str | None = Field(default=None, max_length=4000)
