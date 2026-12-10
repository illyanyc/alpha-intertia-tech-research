"""Epoch configs in ``epochs/*.toml``: a named corpus + phenomenon plus the plan around it.

The runner uses only ``corpus`` and ``phenomenon``. The rest (sources to ingest, modeling plan,
Lean target, kill criteria) is for Illya, the dashboard, and the reviewer.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, Field

from research.epoch import EpochSpec
from research.models import Corpus

EPOCHS_DIR = Path(__file__).resolve().parents[2] / "epochs"


class Source(BaseModel):
    key: str
    shelf: str
    url: str | None = None
    doi: str | None = None
    path: str | None = None  # a local Markdown file (absolute, or relative to the repository root)
    title: str | None = None
    license: str | None = None
    why: str = ""


class ConfigBudget(BaseModel):
    suggested_epoch_usd: float | None = None
    max_epochs_for_this_config: int | None = None


class EpochConfig(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9\-]{2,63}$")
    corpus: Corpus
    title: str
    phenomenon: str = Field(min_length=3, max_length=4000)
    framing: str = ""
    budget: ConfigBudget = Field(default_factory=ConfigBudget)
    sources: list[Source] = Field(default_factory=list)
    modeling: dict[str, object] = Field(default_factory=dict)
    lean: dict[str, object] = Field(default_factory=dict)
    engineering: dict[str, object] = Field(default_factory=dict)
    decision: dict[str, object] = Field(default_factory=dict)

    def spec(self) -> EpochSpec:
        return EpochSpec(corpus=self.corpus, phenomenon=self.phenomenon.strip(), config_name=self.name)


class ConfigPreset(BaseModel):
    name: str
    title: str
    corpus: Corpus
    phenomenon: str
    suggested_epoch_usd: float | None


def load_config(path: Path) -> EpochConfig:
    data = tomllib.loads(path.read_text())
    cfg = EpochConfig.model_validate(data)
    if cfg.name != path.stem:
        raise ValueError(f"{path.name}: name {cfg.name!r} must match the file name")
    return cfg


def load_all(root: Path = EPOCHS_DIR) -> list[EpochConfig]:
    return [load_config(p) for p in sorted(root.glob("*.toml"))] if root.exists() else []


def presets(root: Path = EPOCHS_DIR) -> list[ConfigPreset]:
    return [
        ConfigPreset(name=c.name, title=c.title, corpus=c.corpus, phenomenon=c.phenomenon.strip(),
                     suggested_epoch_usd=c.budget.suggested_epoch_usd)
        for c in load_all(root)
    ]
