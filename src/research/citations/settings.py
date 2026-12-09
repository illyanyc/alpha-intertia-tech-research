"""``config/citations.toml``."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, Field

from research.spend import CONFIG_DIR


class ResolveSettings(BaseModel):
    online: bool = False
    max_lookups_per_run: int = Field(default=30, ge=0)
    not_found_ttl_days: int = Field(default=7, ge=0)
    timeout_s: float = Field(default=10.0, gt=0)
    min_interval_s: dict[str, float] = Field(default_factory=lambda: {"api.crossref.org": 1.0,
                                                                       "export.arxiv.org": 3.0})


class CitationSettings(BaseModel):
    enabled: bool = True
    judge: bool = True
    batch_size: int = Field(default=12, ge=1, le=40)
    max_items_per_artifact: int = Field(default=40, ge=0)
    passage_chars: int = Field(default=1200, ge=100)
    unjudged_blocks: bool = True
    quote_min_chars: int = Field(default=20, ge=1)
    room_batch_messages: int = Field(default=4, ge=1)
    room_usd: float = Field(default=0.05, ge=0)
    sweep_usd_per_day: float = Field(default=0.25, ge=0)
    sweep_interval_s: float = Field(default=900, gt=0)
    sweep_max_artifacts: int = Field(default=20, ge=0)
    resolve: ResolveSettings = Field(default_factory=ResolveSettings)

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "citations.toml") -> CitationSettings:
        if not path.exists():
            return cls()
        return cls.model_validate(tomllib.loads(path.read_text()))
