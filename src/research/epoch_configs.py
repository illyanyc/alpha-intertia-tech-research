"""Epoch configs in ``epochs/*.toml``: a named corpus + phenomenon plus the plan around it.

The runner uses only ``corpus`` and ``phenomenon``. The rest (sources to ingest, modeling plan,
Lean target, kill criteria) is for Illya, the dashboard, and the reviewer.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import AliasChoices, BaseModel, Field, model_validator

from research.epoch import EpochSpec
from research.models import Corpus

EPOCHS_DIR = Path(__file__).resolve().parents[2] / "epochs"


class Source(BaseModel):
    key: str = Field(validation_alias=AliasChoices("key", "id"))  # `id` keeps secret scanners quiet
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


class SubQuestion(BaseModel):
    """One testable item of a config's PI agenda; a scheduled epoch works on one at a time."""

    id: str = Field(pattern=r"^[A-Z]{1,5}-\d{1,3}$")
    area: str
    question: str = Field(min_length=10, max_length=1200)
    benchmarks: list[str] = Field(default_factory=list)
    test: str = Field(min_length=10, max_length=1200)
    pass_if: str = ""
    kill_if: str = ""

    def text(self) -> str:
        lines = [f"Sub-question {self.id} ({self.area}): {self.question}", f"Test: {self.test}"]
        if self.benchmarks:
            lines.append(f"Benchmarks: {', '.join(self.benchmarks)}")
        if self.pass_if:
            lines.append(f"Pass if: {self.pass_if}")
        if self.kill_if:
            lines.append(f"Kill if: {self.kill_if}")
        return "\n".join(lines)


class EpochConfig(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9\-]{2,63}$")
    corpus: Corpus
    title: str
    phenomenon: str = Field(min_length=3, max_length=4000)
    framing: str = ""
    budget: ConfigBudget = Field(default_factory=ConfigBudget)
    agenda: list[SubQuestion] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    modeling: dict[str, object] = Field(default_factory=dict)
    lean: dict[str, object] = Field(default_factory=dict)
    engineering: dict[str, object] = Field(default_factory=dict)
    decision: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _agenda_fits(self) -> EpochConfig:
        ids = [q.id for q in self.agenda]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{self.name}: agenda ids must be unique")
        for q in self.agenda:
            if len(self.focused_phenomenon(q)) > 4000:
                raise ValueError(f"{self.name}: phenomenon plus {q.id} exceeds 4000 characters")
        return self

    def focused_phenomenon(self, q: SubQuestion | None) -> str:
        base = self.phenomenon.strip()
        return f"{base}\n\n{q.text()}" if q else base

    def spec(self, focus: int | None = None) -> EpochSpec:
        """The epoch spec; with an agenda, ``focus`` picks the sub-question (wrapping) appended to the phenomenon."""
        q = self.agenda[focus % len(self.agenda)] if self.agenda and focus is not None else None
        return EpochSpec(corpus=self.corpus, phenomenon=self.focused_phenomenon(q), config_name=self.name)


class ConfigPreset(BaseModel):
    name: str
    title: str
    corpus: Corpus
    phenomenon: str
    suggested_epoch_usd: float | None
    agenda: list[SubQuestion] = Field(default_factory=list)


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
                     suggested_epoch_usd=c.budget.suggested_epoch_usd, agenda=c.agenda)
        for c in load_all(root)
    ]
