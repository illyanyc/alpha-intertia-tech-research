"""Lab settings read from ``config/models.toml``: the lab switch, pre-reserved audit, escalation
limits, and the optional Leanstral batch. Dollar figures here are budgeting inputs, never caps;
caps live only in ``config/caps.toml``."""

from __future__ import annotations

from pydantic import BaseModel, Field


class LabSettings(BaseModel):
    enabled: bool = False
    pi_decision_hold_usd: float = Field(default=0.44, ge=0)
    faculty_hold_usd: float = Field(default=0.35, ge=0)
    card_revisions: int = Field(default=1, ge=0, le=2)


class EscalationSettings(BaseModel):
    tier: str = "pi"
    per_epoch: int = Field(default=1, ge=0, le=1)
    min_remaining_usd: float = Field(default=0.50, ge=0)


class LeanBatchSettings(BaseModel):
    enabled: bool = False
    model: str = "leanstral-1.5"
    gpu: str = "H200"
    usd_per_hour: float = Field(default=4.99, gt=0)
    max_minutes: int = Field(default=10, ge=1, le=60)

    def hold_usd(self) -> float:
        return round(self.usd_per_hour * self.max_minutes / 60, 4)
