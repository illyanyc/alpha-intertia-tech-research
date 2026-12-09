"""The independence rule, the faculty verdict, and the escalation rules. No model calls."""

import pytest

from agentfakes import caps
from labfakes import lab_prices, lab_routing
from research.checks import CheckResult
from research.lab.escalation import (
    EscalationBudget,
    card_rewrite_wanted,
    lean_next,
    notebook_models,
    research_rerun_model,
)
from research.lab.independence import Review, faculty_verdict, judge
from research.models import Agenda, EpochDecision, FacultyReading, Objection, RefereeReply, RefereeReport
from research.spend import SpendLedger

PASS = [CheckResult(name="Pack", passed=True), CheckResult(name="Spend", passed=True)]
FAIL = [CheckResult(name="Pack", passed=False, detail="bad quote"), CheckResult(name="Spend", passed=True)]


def review(name, family, verdict):
    return Review(reviewer=name, family=family, verdict=verdict)


def report(artifact, family, verdict, author_family="anthropic", round_=1):
    objections = [] if verdict in ("accept", "minor") else [Objection(target="step:0", text="unsupported")]
    return RefereeReport(verdict=verdict, objections=objections, summary="", artifact=artifact,
                         referee=f"validator_{artifact}", model=f"{family}-m", family=family,
                         author_model=f"{author_family}-m", author_family=author_family, round=round_)


def test_same_family_may_veto_but_never_approve_alone():
    same = judge("card", "anthropic", [review("sonnet", "anthropic", "accept")], gates_passed=True)
    assert not same.approved and "outside the author's family" in same.reason
    veto = judge("card", "anthropic", [review("kimi", "moonshot", "accept"), review("sonnet", "anthropic", "reject")],
                 gates_passed=True)
    assert not veto.approved and veto.vetoed_by == ["sonnet"]
    ok = judge("card", "anthropic", [review("kimi", "moonshot", "minor"), review("sonnet", "anthropic", "accept")],
               gates_passed=True)
    assert ok.approved and ok.approved_by == ["kimi"]


def test_gates_veto_and_unknown_families_never_approve():
    assert not judge("card", "anthropic", [review("kimi", "moonshot", "accept")], gates_passed=False).approved
    assert not judge("card", "anthropic", [review("x", None, "accept")], gates_passed=True).approved
    assert not judge("card", None, [review("kimi", "moonshot", "accept")], gates_passed=True).approved


def test_referee_reply_needs_objections_to_block():
    with pytest.raises(ValueError):
        RefereeReply(verdict="reject", objections=[])
    RefereeReply(verdict="accept")


def verdict(*, checks=PASS, decision="ship-candidate", chair="accept", reader="accept", referees=None):
    referees = referees if referees is not None else [report("card", "moonshot", "accept"),
                                                      report("work", "anthropic", "accept", author_family="moonshot")]
    return faculty_verdict(
        epoch_id="e1", checks=checks, referees=referees,
        authors={"card": "anthropic", "work": "moonshot"},
        decision=EpochDecision(decision=decision, rationale="r"),
        chair=review("chair", "anthropic", chair), reader=review("reader", "zai", reader),
        reading=FacultyReading(approve=reader == "accept"),
    )


def test_faculty_counts_and_ships_when_everything_agrees():
    v = verdict()
    assert v.counts and v.ships and not v.needs_owner


def test_a_failed_gate_means_nothing_counts():
    v = verdict(checks=FAIL)
    assert not v.counts and not v.ships and any("gate failed" in f for f in v.findings)


def test_reader_approval_is_required():
    v = verdict(reader="reject", decision="kill")
    assert not v.counts and "the independent reader did not approve" in v.findings


def test_split_on_a_ship_candidate_goes_to_illya():
    v = verdict(chair="major")
    assert not v.ships and v.needs_owner and any("Illya decides" in f for f in v.findings)
    v2 = verdict(reader="reject")
    assert v2.needs_owner and not v2.counts


def test_chair_alone_cannot_approve_anthropic_work():
    """The card is Anthropic-authored; without Validator A, the Sonnet chair cannot approve it alone.
    The reader approves, so the card still needs a non-Anthropic approval, which GLM provides."""
    v = verdict(referees=[report("work", "anthropic", "accept", author_family="moonshot")])
    card = next(j for j in v.judgements if j.artifact == "card")
    assert "reader" in card.approved_by and "chair" not in card.approved_by


def test_only_the_last_referee_round_counts():
    referees = [report("card", "moonshot", "reject", round_=1), report("card", "moonshot", "accept", round_=2),
                report("work", "anthropic", "accept", author_family="moonshot")]
    assert verdict(referees=referees).counts


async def test_one_escalation_per_epoch_and_only_with_money_left(tmp_path):
    ledger = await SpendLedger(lab_prices(), caps(epoch_usd=1.0), tmp_path / "s.sqlite").open()
    budget = EscalationBudget(lab_routing(escalation={"min_remaining_usd": 0.5}), ledger, "e1")
    hold = await ledger.hold("e1", "audit", 0.6)
    assert await budget.take("card rewrite") is None  # $0.40 left after the pre-reservations
    await ledger.release(hold)
    assert await budget.take("card rewrite") == "anth-fable"
    assert await budget.take("critical Lean claim") is None
    assert budget.used == ["card rewrite"]


def test_escalation_rules():
    agenda = Agenda(corpus="quantum", phenomenon="p", question="why?", worth_continuing=True)
    assert card_rewrite_wanted(agenda, report("card", "moonshot", "reject"))
    assert not card_rewrite_wanted(agenda, report("card", "moonshot", "major"))
    assert not card_rewrite_wanted(agenda.model_copy(update={"worth_continuing": False}),
                                   report("card", "moonshot", "reject"))
    kw = dict(batch_tried=False, batch_ok=False, escalated=False)
    assert lean_next(first_pass_ok=True, batch_enabled=False, critical=False, **kw) == "proved"
    assert lean_next(first_pass_ok=False, batch_enabled=True, critical=True, **kw) == "leanstral"
    assert lean_next(first_pass_ok=False, batch_enabled=False, critical=True, **kw) == "escalate"
    assert lean_next(first_pass_ok=False, batch_enabled=False, critical=False, **kw) == "unverified"
    assert lean_next(first_pass_ok=False, batch_enabled=True, batch_tried=True, batch_ok=False, critical=True,
                     escalated=True) == "unverified"
    routing = lab_routing(retries={"notebook_attempts": 2})
    assert notebook_models(routing) == [None, None, "anth-sonnet"]
    assert research_rerun_model(routing, pack_passed=False) == "anth-haiku"
    assert research_rerun_model(routing, pack_passed=True) is None
