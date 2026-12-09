"""Typed handoffs for the self-development loop."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from research.selfdev.guard import GuardVerdict

CheckpointKind = Literal["protected_core", "cap_increase", "new_paid_resource", "rollbacks"]


def utcnow() -> datetime:
    return datetime.now(UTC)


class CodeChange(BaseModel):
    path: str = Field(min_length=1, max_length=300)
    content: str = Field(max_length=200_000, description="the full new file content")


class ProtectedRequest(BaseModel):
    path: str = Field(max_length=300)
    why: str = Field(max_length=4000)


class DeveloperReply(BaseModel):
    """What the developer model returns."""

    summary: str = Field(min_length=1, max_length=200)
    rationale: str = Field(max_length=8000)
    changes: list[CodeChange] = Field(default_factory=list, max_length=8)
    protected_requests: list[ProtectedRequest] = Field(default_factory=list, max_length=8)


class CheckpointRequest(BaseModel):
    kind: CheckpointKind
    detail: str


class CodeProposal(BaseModel):
    epoch_id: str
    created_at: datetime = Field(default_factory=utcnow)
    branch: str
    base_rev: str = Field(description="the commit the developer read; the PR branches from it")
    summary: str
    rationale: str
    changes: list[CodeChange]
    diff: str
    verdict: GuardVerdict | None = None
    rejected: list[str] = Field(default_factory=list)
    checkpoints: list[CheckpointRequest] = Field(default_factory=list)

    @property
    def actionable(self) -> bool:
        return bool(self.changes) and self.verdict is not None and self.verdict.eligible
