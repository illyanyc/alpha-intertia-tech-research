"""Epoch configs in ``epochs/*.toml``: a named corpus + phenomenon plus the plan around it.

The runner uses only ``corpus`` and ``phenomenon``. The rest (sources to ingest, modeling plan,
Lean target, kill criteria) is for Illya, the dashboard, and the reviewer.
"""

from __future__ import annotations

import asyncio
import tomllib
from pathlib import Path
from typing import Any, Protocol

from pydantic import AliasChoices, BaseModel, Field, model_validator

from research.agents.solver import REQUIRED_PREFIX
from research.epoch import EpochSpec
from research.models import Corpus, SearchRequest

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


class StartGate(BaseModel):
    """The scheduler runs this config only once its corpus can fill an evidence pack."""

    min_seed_sources: int = Field(default=0, ge=0)  # this config's [[sources]] already written to the corpus
    min_probe_hits: int = Field(default=0, ge=0)  # hits a search for the phenomenon returns


class SubQuestion(BaseModel):
    """One testable item of a config's PI agenda; a scheduled epoch works on one at a time."""

    id: str = Field(pattern=r"^[A-Z]{1,5}-\d{1,3}$")
    area: str
    question: str = Field(min_length=10, max_length=1200)
    benchmarks: list[str] = Field(default_factory=list)
    test: str = Field(min_length=10, max_length=1200)
    pass_if: str = ""
    kill_if: str = ""
    # Prediction keys the card must carry (enforced on the solver's card, see agents.solver.required_predictions).
    required_predictions: list[str] = Field(default_factory=list, max_length=12)

    def text(self) -> str:
        lines = [f"Sub-question {self.id} ({self.area}): {self.question}", f"Test: {self.test}"]
        if self.benchmarks:
            lines.append(f"Benchmarks: {', '.join(self.benchmarks)}")
        if self.pass_if:
            lines.append(f"Pass if: {self.pass_if}")
        if self.kill_if:
            lines.append(f"Kill if: {self.kill_if}")
        if self.required_predictions:
            lines.append(f"{REQUIRED_PREFIX} {', '.join(self.required_predictions)}")
        return "\n".join(lines)


class EpochConfig(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9\-]{2,63}$")
    corpus: Corpus
    title: str
    topic: str = ""  # the research topic's short name on the dashboard's topic switch
    primary_topic: bool = False
    phenomenon: str = Field(min_length=3, max_length=4000)
    framing: str = ""
    budget: ConfigBudget = Field(default_factory=ConfigBudget)
    start_gate: StartGate = Field(default_factory=StartGate)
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
    # One phenomenon per agenda sub-question (the scheduler rotates through them); empty without an agenda.
    phenomena: list[str] = Field(default_factory=list)
    ready: bool = True
    ready_reason: str = ""


class ReadinessStore(Protocol):
    async def get(self, corpus: Any, item_id: str) -> Any: ...
    async def search(self, req: SearchRequest, *, lexical_only: bool = False) -> Any: ...


async def readiness(cfg: EpochConfig, store: ReadinessStore) -> tuple[bool, str]:
    """Whether ``cfg``'s start gate passes on the live corpus, and why not."""
    gate = cfg.start_gate
    if gate.min_seed_sources:
        found = await asyncio.gather(*(store.get(cfg.corpus, f"{s.key}#0") for s in cfg.sources))
        have = sum(f is not None for f in found)
        if have < gate.min_seed_sources:
            return False, f"{have} of {gate.min_seed_sources} required seed sources are in {cfg.corpus}"
    if gate.min_probe_hits:
        resp = await store.search(SearchRequest(corpus=cfg.corpus, query=cfg.phenomenon.strip()[:2000],
                                                k=min(100, gate.min_probe_hits)))
        if len(resp.hits) < gate.min_probe_hits:
            return False, f"a search for the phenomenon returns {len(resp.hits)} of {gate.min_probe_hits} hits"
    return True, ""


def load_config(path: Path) -> EpochConfig:
    data = tomllib.loads(path.read_text())
    cfg = EpochConfig.model_validate(data)
    if cfg.name != path.stem:
        raise ValueError(f"{path.name}: name {cfg.name!r} must match the file name")
    return cfg


def load_all(root: Path = EPOCHS_DIR) -> list[EpochConfig]:
    return [load_config(p) for p in sorted(root.glob("*.toml"))] if root.exists() else []


def preset(c: EpochConfig, ready: bool = True, reason: str = "") -> ConfigPreset:
    return ConfigPreset(name=c.name, title=c.title, corpus=c.corpus, phenomenon=c.phenomenon.strip(),
                        suggested_epoch_usd=c.budget.suggested_epoch_usd, agenda=c.agenda,
                        phenomena=[c.focused_phenomenon(q) for q in c.agenda], ready=ready, ready_reason=reason)


class Topic(BaseModel):
    corpus: Corpus
    label: str
    primary: bool = False


def topics(root: Path = EPOCHS_DIR) -> list[Topic]:
    """One topic per corpus that has an epoch config, primary first."""
    out: dict[str, Topic] = {}
    for c in load_all(root):
        t = out.get(c.corpus) or Topic(corpus=c.corpus, label=c.topic or c.corpus)
        out[c.corpus] = t.model_copy(update={"primary": t.primary or c.primary_topic,
                                             "label": c.topic or t.label})
    return sorted(out.values(), key=lambda t: (not t.primary, t.label))


def presets(root: Path = EPOCHS_DIR) -> list[ConfigPreset]:
    return [preset(c) for c in load_all(root)]


async def live_presets(store: ReadinessStore, root: Path = EPOCHS_DIR) -> list[ConfigPreset]:
    """Presets with each start gate checked against the store; a gate that cannot be checked reads as not ready."""
    out = []
    for c in load_all(root):
        try:
            ready, reason = await readiness(c, store)
        except Exception as exc:  # noqa: BLE001 - the store may be unreachable; never run an unchecked config
            ready, reason = False, f"start gate not checked: {type(exc).__name__}"
        out.append(preset(c, ready, reason))
    return out
