"""Lab agent calls: the PI's agenda and decision, and the two validators.

Validators referee one artifact each, blind to the author's trace: they see the artifact, the
EvidencePack, and the runner checks, and every objection must point at a card step, a hit id,
``notebook``, or ``path``.
"""

from __future__ import annotations

import json
import re

from pydantic import BaseModel

from research.agents.base import AgentDeps
from research.chat.models import RoomOutcome
from research.checks import CheckResult
from research.models import (
    Agenda,
    Artifact,
    CoreProgress,
    EpochDecision,
    EvidencePack,
    MechanismCard,
    ModelRun,
    ProductPath,
    RefereeReply,
    RefereeReport,
)

AGENDA_TASK = "This is the Agenda call. Return JSON matching Agenda."
DECISION_TASK = "This is the Decision call. Return JSON matching EpochDecision.\n\n"
_STEP = re.compile(r"^step:(\d+)$")


def check_agenda(agenda: Agenda, corpus: str, phenomenon: str) -> None:
    if agenda.corpus != corpus or agenda.phenomenon != phenomenon:
        raise ValueError("agenda corpus and phenomenon must match the queued epoch verbatim")


async def run_agenda(deps: AgentDeps, corpus: str, phenomenon: str) -> Agenda:
    ctx = await deps.context(corpus, phenomenon, task=AGENDA_TASK,
                             graph_hints=await deps.pi_graph_hints(corpus, phenomenon))
    rooms_min = deps.rooms.settings.pi_initial_min if deps.rooms is not None else 0
    return await deps.call_json("pi", ctx, Agenda, validate=lambda a: check_agenda(a, corpus, phenomenon),
                                rooms_min=rooms_min)


def objection_targets(artifact: Artifact, pack: EvidencePack, card: MechanismCard) -> tuple[set[str], int]:
    """Allowed non-step targets, and the number of card steps."""
    extra = {"notebook", "path"} if artifact == "work" else set()
    return pack.hit_ids() | extra, len(card.steps)


def check_reply(reply: RefereeReply, targets: set[str], steps: int) -> None:
    bad = []
    for o in reply.objections:
        m = _STEP.match(o.target)
        if (m and int(m.group(1)) >= steps) or (not m and o.target not in targets):
            bad.append(o.target)
    if bad:
        # Name only the targets this artifact allows: a card referee told "notebook, or path" kept using them
        # (epoch 20261211T212854Z-a26006 failed after three such attempts).
        extra = sorted(t for t in ("notebook", "path") if t in targets)
        allowed = ", ".join([f"step:N (N < {steps})", "a hit id from the evidence pack", *extra])
        hint = "" if extra else "; this is a card review, so there is no notebook or product path to target"
        raise ValueError(f"objection targets must be {allowed}{hint}: {bad[:5]}")


def _gate_lines(checks: list[CheckResult]) -> str:
    return "\n".join(c.line() for c in checks) or "(no runner checks yet)"


async def run_referee(
    deps: AgentDeps,
    role: str,
    artifact: Artifact,
    *,
    card: MechanismCard,
    pack: EvidencePack,
    checks: list[CheckResult],
    author_model: str,
    model_run: ModelRun | None = None,
    path: ProductPath | None = None,
    round_: int = 1,
) -> RefereeReport:
    shown: dict[str, BaseModel | None] = {"card": card} if artifact == "card" else \
        {"card": card, "model_run": model_run, "product_path": path}
    body = json.dumps({k: v.model_dump(mode="json") if v else None for k, v in shown.items()}, indent=1)
    task = (f"Artifact under review: {artifact}.\n{body}\n\nRunner checks:\n{_gate_lines(checks)}\n\n"
            "Return only JSON matching RefereeReply.")
    ctx = await deps.context(pack.corpus, pack.phenomenon, scratch=pack, task=task,
                             graph_hints=await deps.validator_graph_hints(pack.corpus, card))
    targets, steps = objection_targets(artifact, pack, card)
    reply = await deps.call_json(role, ctx, RefereeReply, validate=lambda r: check_reply(r, targets, steps),
                                 prompt="validator")
    routing = deps.models.routing
    model = routing.agents[role].model
    return RefereeReport(**reply.model_dump(), artifact=artifact, referee=role, model=model,
                         family=routing.family(model), author_model=author_model,
                         author_family=routing.family(author_model), round=round_)


def latest_reports(referees: list[RefereeReport]) -> list[RefereeReport]:
    """The last round per artifact; earlier rounds were answered by a revision."""
    last: dict[str, RefereeReport] = {}
    for r in referees:
        if r.artifact not in last or r.round >= last[r.artifact].round:
            last[r.artifact] = r
    return list(last.values())


def revision_task(agenda: Agenda | None, report: RefereeReport) -> str:
    lines = "\n".join(f"- {o.target}: {o.text}" for o in report.objections)
    question = f"PI question: {agenda.question}\n\n" if agenda else ""
    return (f"{question}A referee returned {report.verdict} on your card. Revise once, answering each "
            f"objection from the evidence, or refuse if it cannot be answered:\n{lines}")


async def run_decision(
    deps: AgentDeps,
    *,
    agenda: Agenda | None,
    card: MechanismCard | None,
    referees: list[RefereeReport],
    checks: list[CheckResult],
    model_run: ModelRun | None,
    corpus: str,
    phenomenon: str,
    rooms: list[RoomOutcome] | None = None,
    rooms_refused: list[str] | None = None,
) -> EpochDecision:
    summary = {
        "agenda": agenda.model_dump(mode="json") if agenda else None,
        "card": card.model_dump(mode="json") if card else None,
        "referees": [r.model_dump(mode="json", exclude={"author_model"}) for r in referees],
        "model_run": model_run.model_dump(mode="json") if model_run else None,
        "checks": [c.line() for c in checks],
    }
    if rooms or rooms_refused:
        summary["rooms_advisory_not_evidence"] = {
            "closed": [r.model_dump(mode="json", exclude={"cost_usd"}) for r in rooms or []],
            "refused": rooms_refused or [],
        }
    ctx = await deps.context(corpus, phenomenon, task=DECISION_TASK + json.dumps(summary, indent=1))

    def validate(d: EpochDecision) -> None:
        blocked = any(not c.passed for c in checks) or any(r.verdict == "reject" for r in referees)
        if d.decision == "ship-candidate" and blocked:
            raise ValueError("a failed runner check or a referee reject rules out ship-candidate")
        if d.decision == "parked":
            raise ValueError("decision is continue, kill or ship-candidate; the runner sets parked")

    return await deps.call_json("pi", ctx, EpochDecision, validate=validate, allow_rooms=False)


def park_if_incomplete(decision: EpochDecision | None, progress: CoreProgress | None) -> EpochDecision | None:
    """A kill decided while the corpus's core crawl is incomplete is parked, not final: the evidence base was
    partial, and the scheduler requeues the phenomenon once the core finishes."""
    if decision is None or decision.decision != "kill" or progress is None or progress.complete:
        return decision
    note = (f"Parked: the PI decided kill while the {progress.corpus} core crawl had processed {progress.line()}; "
            "the scheduler requeues this phenomenon when the core finishes. PI rationale: ")
    return decision.model_copy(update={"decision": "parked", "rationale": (note + decision.rationale)[:3000]})
