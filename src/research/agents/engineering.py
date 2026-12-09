"""Engineering agent: a mechanism card becomes a product path, or a refusal.

The runner decides refusal deterministically from the card and the gate results. When the rule
says refuse, no model call is made and the refused path lists why. Otherwise the agent writes the
path and may ask one narrower research question, once.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from pydantic import BaseModel

from research.agents.base import AgentDeps
from research.models import EvidencePack, LeanResult, MechanismCard, ModelRun, ProductPath


class GateSummary(BaseModel):
    lean: LeanResult | None = None
    model: ModelRun | None = None


class EngineeringDraft(ProductPath):
    research_callback: str | None = None


ResearchFn = Callable[[str], Awaitable[EvidencePack]]


def refusal_reasons(card: MechanismCard, gates: GateSummary) -> list[str]:
    """The one failure rule. Unverified pure_math claims do not refuse; failed formalized ones do."""
    if card.refused:
        return [f"mechanism card refused: {card.statement}"]
    reasons = [
        f"formalized pure_math claim failed the Lean check: {c.english}"
        for c in card.math_claims
        if c.kind == "pure_math" and c.status == "failed"
    ]
    if gates.model is None or not gates.model.required:
        reasons.append("no model run: the product path needs the notebook named by the card")
    elif not gates.model.matched:
        reasons.append("required model run did not match the card's predictions")
    return reasons


def refused_path(reasons: list[str]) -> ProductPath:
    return ProductPath(
        refused=True, artifact="", already_exists=[], next_experiment="", claims_refused=reasons,
        who_it_is_for="", risks=[],
    )


async def run_engineering(
    deps: AgentDeps, card: MechanismCard, pack: EvidencePack, gates: GateSummary, research: ResearchFn | None = None
) -> ProductPath:
    reasons = refusal_reasons(card, gates)
    if reasons:
        return refused_path(reasons)

    task = f"Gate results (computed by the runner):\n{gates.model_dump_json(indent=1)}"
    ctx = await deps.context(card.corpus, card.phenomenon, scratch=card, hits=pack.all_hits(), task=task)
    draft = await deps.call_json("engineering", ctx, EngineeringDraft)
    if draft.research_callback and research is not None:
        extra = await research(draft.research_callback)
        hits = extra.all_hits() + pack.all_hits()
        ctx = ctx.model_copy(update={
            "hits": hits,
            "task": task + "\n\nYour one research callback is used. Do not set research_callback again.",
        })
        draft = await deps.call_json("engineering", ctx, EngineeringDraft)
    return ProductPath.model_validate(draft.model_dump(exclude={"research_callback"}))
