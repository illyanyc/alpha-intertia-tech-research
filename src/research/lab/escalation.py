"""Escalation rules for the lab.

* One escalation to the escalation tier (the PI's model) per epoch, and only if at least
  ``min_remaining_usd`` of the epoch cap is left after settled spend and every reservation,
  including the pre-reserved audit. Only the PI spends it; it never raises a cap, overrides a gate,
  or overturns a validator without a faculty finding.
* Card: a validator reject after the researcher's one revision ends the line, unless the PI marked
  the phenomenon worth continuing and the escalation is available; then the PI's model rewrites the
  card once.
* Lean: Sonnet pass@2, then the Leanstral batch (when enabled), then ``unverified``; the PI's model
  gets one attempt only on a claim the PI marked critical.
* Notebook: a crash gets one retry on the routed model, then the tier fallback. ``matched=false``
  is a result and is never escalated.
* Undergrads: a failed quote-match check reruns on the tier fallback (Haiku-class).
* Faculty split on a ship candidate: Illya decides (see ``independence``).
* PI outage: the PI tier falls back within its own family (checked by ``check_lab_routing``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from research.models import APPROVING_VERDICTS, Agenda, RefereeReport
from research.models_client import Routing
from research.spend import SpendLedger

BANNED_VENDOR_MARKERS = ("gpt", "openai", "gemini", "google", "o1-", "o3-", "o4-")

LeanStep = Literal["proved", "leanstral", "escalate", "unverified"]


def check_lab_routing(routing: Routing) -> list[str]:
    """Static rules for the lab config. Returns problems; empty means the config is usable."""
    problems = []
    for model in sorted(routing.models()):
        if any(marker in model.lower() for marker in BANNED_VENDOR_MARKERS):
            problems.append(f"{model}: no Gemini or OpenAI models")
        if routing.family(model) is None:
            problems.append(f"{model}: no family in [families]")
    pi = routing.tiers.get(routing.escalation.tier)
    if pi and pi.fallback and routing.family(pi.fallback) != routing.family(pi.model):
        problems.append("the PI falls back only within its own family (a degraded PI is worse than no epoch)")
    reader = routing.agents.get("faculty_reader")
    if reader is not None:
        authors = {routing.family(routing.agents[r].model) for r in
                   ("pi", "research", "solver", "formalizer", "lean", "modeling", "engineering")
                   if r in routing.agents}
        if routing.family(reader.model) in authors:
            problems.append("the faculty reader must come from a family that authors nothing")
    return problems


@dataclass
class EscalationBudget:
    """Tracks the epoch's single escalation."""

    routing: Routing
    ledger: SpendLedger
    epoch_id: str
    used: list[str] = field(default_factory=list)

    async def remaining_usd(self) -> float:
        b = await self.ledger.budget(self.epoch_id)
        return b.epoch_usd_cap - b.epoch_usd_spent - b.epoch_usd_reserved

    async def take(self, reason: str) -> str | None:
        """Return the escalation model and record ``reason``, or None if the escalation is not available."""
        cfg = self.routing.escalation
        model = self.routing.escalation_model()
        if model is None or len(self.used) >= cfg.per_epoch:
            return None
        if await self.remaining_usd() < cfg.min_remaining_usd:
            return None
        self.used.append(reason)
        return model


def card_rewrite_wanted(agenda: Agenda | None, report: RefereeReport) -> bool:
    """After the researcher's revision was rejected: does the PI want the one rewrite?"""
    return report.verdict == "reject" and agenda is not None and agenda.worth_continuing


def needs_revision(report: RefereeReport) -> bool:
    return report.verdict not in APPROVING_VERDICTS


def lean_next(*, first_pass_ok: bool, batch_enabled: bool, batch_tried: bool, batch_ok: bool,
              critical: bool, escalated: bool) -> LeanStep:
    if first_pass_ok or batch_ok:
        return "proved"
    if batch_enabled and not batch_tried:
        return "leanstral"
    if critical and not escalated:
        return "escalate"
    return "unverified"


def notebook_models(routing: Routing, role: str = "modeling") -> list[str | None]:
    """Model per notebook attempt: the routed model for each configured attempt, then the fallback.

    ``None`` means the routed model. Only an execution failure moves to the next attempt."""
    attempts: list[str | None] = [None] * max(1, routing.retry("notebook_attempts", 2))
    fallback = routing.fallback(role)
    return attempts + ([fallback] if fallback else [])


def research_rerun_model(routing: Routing, pack_passed: bool) -> str | None:
    """The undergrad tier's fallback when the quote-match check failed; None means no rerun."""
    return None if pack_passed else routing.fallback("research")
