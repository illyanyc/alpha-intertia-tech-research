"""The reviewer and developer see why a card was blocked (checkpoints from epochs f150e4, 0b2fed, a45812:
the record they read said only "card majored by validator_card" and "6 blocking")."""

import json
from datetime import UTC, datetime

from research.agents.review import review_messages
from research.citations.models import CitationReport, ClaimCheck, Issue
from research.epoch import EpochRecord, EpochSpec
from research.models import LabRecord, Objection, RefereeReport
from research.prompting import PromptLibrary


def record() -> EpochRecord:
    major = RefereeReport(verdict="major", objections=[Objection(target="step:4", text="the sweep certifies only "
                          "sampled points")], summary="range-wide result not certified", artifact="card",
                          referee="validator_card", model="kimi", family="moonshot", author_model="opus",
                          author_family="anthropic", round=2)
    cit = CitationReport(report_id="cit-1", artifact_kind="epoch", artifact_key="e:epoch", artifact_sha256="0" * 64,
                         claims=[ClaimCheck(claim_id="card.constraint:5", text="X and Y are sufficient sizes.",
                                            citations=["gridbench-amplitude-limit#3"], inherited=True,
                                            issues=[Issue(code="unsupported", severity="block",
                                                          detail="no passage defines X or Y")]),
                                 ClaimCheck(claim_id="card.step:0", text="ok", citations=["a#1"],
                                            issues=[Issue(code="partial", severity="warn", detail="part")])])
    return EpochRecord(epoch_id="e", spec=EpochSpec(corpus="energy-grid", phenomenon="grid question"),
                       prompt_version=5, git_rev="abc", started_at=datetime(2026, 12, 11, tzinfo=UTC),
                       outcome="blocked", lab=LabRecord(referees=[major]), citations=cit)


def summary(user: str) -> dict:
    head = user.split("Epoch record (runner-computed checks are final):\n", 1)[1]
    return json.loads(head.split("\n\nCurrent editable prompt bodies:", 1)[0])


def test_review_summary_carries_referee_objections_and_blocking_citations():
    _, user = review_messages(PromptLibrary(), record())
    s = summary(user)
    assert s["referees"] == [{"artifact": "card", "round": 2, "referee": "validator_card", "verdict": "major",
                              "summary": "range-wide result not certified",
                              "objections": [{"target": "step:4", "text": "the sweep certifies only sampled points"}]}]
    assert s["citation_blocking"] == [{"claim_id": "card.constraint:5", "text": "X and Y are sufficient sizes.",
                                       "cited": ["gridbench-amplitude-limit#3"], "inherited": True,
                                       "reasons": ["unsupported: no passage defines X or Y"]}]


def test_records_without_a_lab_or_citations_still_summarize():
    bare = record().model_copy(update={"lab": None, "citations": None})
    s = summary(review_messages(PromptLibrary(), bare)[1])
    assert s["referees"] == [] and s["citation_blocking"] == []
