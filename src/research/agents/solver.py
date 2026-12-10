"""Solver: one EvidencePack in, a MechanismCard or a refusal out. No fresh search."""

from __future__ import annotations

from research.agents.base import AgentDeps
from research.models import EvidencePack, MechanismCard


def check_card(card: MechanismCard, pack: EvidencePack) -> None:
    """Runner-side rules the model cannot waive. Raises ValueError, which triggers a repair retry."""
    if card.corpus != pack.corpus or card.phenomenon != pack.phenomenon:
        raise ValueError("card corpus and phenomenon must match the pack verbatim")
    ids = pack.hit_ids()
    cited = card.supported_by + card.ruled_out_by + [i for p in card.inputs for i in p.source_hit_ids]
    unknown = sorted({i for i in cited if i not in ids})
    if unknown:
        raise ValueError(f"card cites ids that are not in the pack: {unknown[:5]}")
    for claim in card.math_claims:
        if claim.lean_statement is not None:
            raise ValueError("the solver does not write Lean statements; leave lean_statement null")
        if claim.kind == "pure_math" and claim.status != "unverified":
            raise ValueError("a new pure_math claim starts unverified")
    if not card.refused and not card.inputs and card.predictions:
        raise ValueError("predictions need inputs with source hit ids for the notebook")


async def run_solver(deps: AgentDeps, pack: EvidencePack, *, task: str | None = None,
                     model: str | None = None) -> MechanismCard:
    """``task`` carries the PI's question or a referee's objections; ``model`` is the escalation model
    for the one rewrite the PI may buy."""
    ctx = await deps.context(pack.corpus, pack.phenomenon, scratch=pack, task=task)
    return await deps.call_json("solver", ctx, MechanismCard, validate=lambda c: check_card(c, pack), model=model,
                                fill={"corpus": pack.corpus, "phenomenon": pack.phenomenon})
