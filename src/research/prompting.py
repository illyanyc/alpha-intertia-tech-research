"""Dynamic prompt assembly.

``assemble(agent, ctx)`` concatenates, in order, and omits any missing section:

1. the agent's template in ``prompts/`` (with the fixed ``HEADER.md`` prepended by the runner)
2. corpus line
3. phenomenon, verbatim
4. budget line
5. scratch: the previous stage's Pydantic JSON only (never a transcript)
6. retrieved hits, at most 12
6b. the corpus's reference-data catalog (``research.refdata``), labeled as not evidence
7. up to 5 lessons from ``agent-memory``, labeled as hints, not evidence
8. up to 8 graph hints (gaps, claim history, prior art), labeled as hints, not evidence
9. up to 3 prior-epoch failure lines from committed manifests

The research agent gets no scratch and no hits: it must call the store itself.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from research.models import Budget, EvidencePack, Hit, Lesson

MAX_HITS = 12
# A whole pack, since the stages after research may cite only what they are shown; a named data card
# alone is several chunks. The prompt budget drops context hits before this cap matters.
MAX_PACK_HITS = 96
MAX_LESSONS = 5
MAX_GRAPH_HINTS = 8
MAX_FAILURES = 3
WORKER_AGENTS = ("research", "solver", "formalizer", "lean", "modeling", "engineering", "review")
# Lab prompts (PI, referees, faculty reader) are part of the audit, so the reviewer cannot edit them.
LAB_PROMPTS = ("pi", "validator", "faculty")
# The citation checker is a gate input, like the lab prompts: no reviewer or bot edits it.
AUDIT_PROMPTS = ("citation",)
AGENTS = WORKER_AGENTS + LAB_PROMPTS + AUDIT_PROMPTS
DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


class PromptBudgetExceeded(RuntimeError):
    """Even with lessons and context hits dropped, the prompt does not fit the reservation."""


class PromptLibrary:
    def __init__(self, root: Path = DEFAULT_PROMPTS_DIR) -> None:
        self.root = root

    @property
    def version(self) -> int:
        return int((self.root / "VERSION").read_text().strip())

    @property
    def header(self) -> str:
        return (self.root / "HEADER.md").read_text().strip()

    def template(self, agent: str) -> str:
        if agent not in AGENTS:
            raise KeyError(f"unknown agent {agent!r}")
        return (self.root / f"{agent}.md").read_text().strip()

    def render(self, agent: str, slots: dict[str, str] | None = None) -> str:
        body = self.template(agent)
        for name, value in (slots or {}).items():
            body = body.replace("{{" + name + "}}", value)
        return body


class PromptContext(BaseModel):
    corpus: str | None = None
    namespace: str | None = None
    phenomenon: str | None = None
    budget: Budget | None = None
    scratch: BaseModel | None = None
    hits: list[Hit] = Field(default_factory=list)
    lessons: list[Lesson] = Field(default_factory=list)
    graph_hints: list[str] = Field(default_factory=list)
    prior_failures: list[str] = Field(default_factory=list)
    reference: str | None = None  # the corpus's reference-data catalog
    task: str | None = None


def trim_hits(hits: list[Hit], limit: int = MAX_HITS) -> list[Hit]:
    return hits[:limit]


def trim_pack(pack: EvidencePack, limit: int = MAX_PACK_HITS, *, drop_context: bool = False) -> EvidencePack:
    """Keep support and contradict first; context fills whatever room is left."""
    support = pack.support[:limit]
    contradict = pack.contradict[: max(0, limit - len(support))]
    room = max(0, limit - len(support) - len(contradict))
    context = [] if drop_context else pack.context[:room]
    return pack.model_copy(update={"support": support, "contradict": contradict, "context": context})


def _budget_line(b: Budget) -> str:
    spent = b.epoch_usd_spent + b.epoch_usd_reserved
    return (
        f"Epoch spent ${spent:.2f} of ${b.epoch_usd_cap:.2f}. "
        "If the next call would exceed the cap, stop and say budget."
    )


def sections(agent: str, ctx: PromptContext, lib: PromptLibrary, *, drop_context: bool = False) -> list[str]:
    out = [lib.header, lib.render(agent)]
    if ctx.corpus:
        out.append(f"Corpus: {ctx.corpus}. Namespace: {ctx.namespace or ctx.corpus}.")
    if ctx.phenomenon:
        out.append(f"Phenomenon:\n{ctx.phenomenon}")
    if ctx.budget:
        out.append(_budget_line(ctx.budget))
    if agent != "research":
        if ctx.scratch is not None:
            scratch = ctx.scratch
            if isinstance(scratch, EvidencePack):
                scratch = trim_pack(scratch, drop_context=drop_context)
            out.append(f"Previous stage ({type(scratch).__name__}):\n{scratch.model_dump_json(indent=1)}")
        hits = trim_hits(ctx.hits)
        if hits:
            lines = "\n".join(h.model_dump_json() for h in hits)
            out.append(f"Retrieved hits:\n{lines}")
    if ctx.reference:
        out.append("Reference data for this corpus (benchmark models and parameters in the store and in the "
                   "notebook sandbox). This list is not evidence: cite the store hits that state a value:\n"
                   + ctx.reference)
    lessons = ctx.lessons[:MAX_LESSONS]
    if lessons:
        lines = "\n".join(f"- (prompt v{ls.prompt_version}, {ls.epoch_id}) {ls.text}" for ls in lessons)
        out.append(f"Lessons from earlier epochs. These are hints, not evidence. Never cite them:\n{lines}")
    graph_hints = ctx.graph_hints[:MAX_GRAPH_HINTS]
    if graph_hints:
        lines = "\n".join(f"- {g}" for g in graph_hints)
        out.append("Graph hints from the citation and concept graph. These are hints, not evidence. A graph path "
                   f"is never a citation: cite only hit ids from the evidence or the store results:\n{lines}")
    failures = ctx.prior_failures[:MAX_FAILURES]
    if failures:
        out.append("Prior epoch failures for this phenomenon:\n" + "\n".join(f"- {f}" for f in failures))
    if ctx.task:
        out.append(f"Task:\n{ctx.task}")
    return out


def assemble(agent: str, ctx: PromptContext, lib: PromptLibrary | None = None) -> str:
    return "\n\n".join(sections(agent, ctx, lib or PromptLibrary()))


def _fitted_sections(
    agent: str, ctx: PromptContext, fits: Callable[[str], bool], lib: PromptLibrary
) -> list[str]:
    """Drop lessons, graph hints and the reference catalog, then context hits (never support or contradict)
    until the prompt fits."""
    no_lessons = ctx.model_copy(update={"lessons": [], "graph_hints": [], "reference": None})
    for attempt_ctx, drop_context in ((ctx, False), (no_lessons, False), (no_lessons, True)):
        parts = sections(agent, attempt_ctx, lib, drop_context=drop_context)
        if fits("\n\n".join(parts)):
            return parts
    raise PromptBudgetExceeded(agent)


def assemble_within(
    agent: str, ctx: PromptContext, fits: Callable[[str], bool], lib: PromptLibrary | None = None
) -> str:
    return "\n\n".join(_fitted_sections(agent, ctx, fits, lib or PromptLibrary()))


def messages_within(
    agent: str, ctx: PromptContext, fits: Callable[[str], bool], lib: PromptLibrary | None = None
) -> tuple[str, str]:
    """Same as ``assemble_within``, split as (system: header + template, user: everything else)."""
    parts = _fitted_sections(agent, ctx, fits, lib or PromptLibrary())
    return "\n\n".join(parts[:2]), "\n\n".join(parts[2:])
