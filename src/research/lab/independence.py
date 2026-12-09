"""The independence rule and the faculty verdict. Pure functions; no model calls.

An artifact counts only if the runner gates pass, nobody vetoes it, and a reviewer from a family that
did not author it approves it. A reviewer of the author's own family may veto (``major`` or
``reject``) but never approves alone. A reviewer whose family is unknown never approves.

The faculty: the runner gates (veto), the independent reader (approval required on every epoch), and
the chair (approves through the same rule, so it is veto-only on Anthropic-authored work). If the
chair and the reader split on a ship candidate, the question goes to Illya, never to a model.
"""

from __future__ import annotations

from pydantic import BaseModel

from research.checks import CheckResult
from research.models import (
    APPROVING_VERDICTS,
    Artifact,
    ArtifactJudgement,
    EpochDecision,
    FacultyReading,
    FacultyVerdict,
    RefereeReport,
    Verdict,
)


class Review(BaseModel):
    reviewer: str
    family: str | None
    verdict: Verdict


def judge(artifact: Artifact, author_family: str | None, reviews: list[Review],
          gates_passed: bool) -> ArtifactJudgement:
    vetoed_by = [r.reviewer for r in reviews if r.verdict not in APPROVING_VERDICTS]
    approved_by = [r.reviewer for r in reviews if r.verdict in APPROVING_VERDICTS
                   and r.family is not None and author_family is not None and r.family != author_family]
    if not gates_passed:
        reason = "a runner gate failed"
    elif vetoed_by:
        reason = f"vetoed by {', '.join(vetoed_by)}"
    elif not approved_by:
        reason = f"no approval from outside the author's family ({author_family or 'unknown'})"
    else:
        reason = f"approved by {', '.join(approved_by)}"
    return ArtifactJudgement(artifact=artifact, author_family=author_family,
                             approved=gates_passed and not vetoed_by and bool(approved_by),
                             approved_by=approved_by, vetoed_by=vetoed_by, reason=reason)


def faculty_verdict(
    *,
    epoch_id: str,
    checks: list[CheckResult],
    referees: list[RefereeReport],
    authors: dict[Artifact, str | None],
    decision: EpochDecision | None,
    chair: Review,
    reader: Review,
    reading: FacultyReading | None = None,
) -> FacultyVerdict:
    """``authors`` maps each artifact the epoch produced to its author's family."""
    gates_passed = bool(checks) and all(c.passed for c in checks)
    findings = [f"gate failed: {c.line()}" for c in checks if not c.passed]
    if reading is not None:
        findings += [f"reader: {f}" for f in reading.findings]
        findings += [f"rubber stamp: {r}" for r in reading.rubber_stamps]
    judgements = []
    for artifact, author_family in authors.items():
        rounds = [r for r in referees if r.artifact == artifact]
        latest = [r for r in rounds if r.round == max(x.round for x in rounds)] if rounds else []
        reviews = [Review(reviewer=r.referee, family=r.family, verdict=r.verdict) for r in latest] + [chair, reader]
        judgements.append(judge(artifact, author_family, reviews, gates_passed))
    reader_ok = reader.verdict in APPROVING_VERDICTS
    chair_ok = chair.verdict in APPROVING_VERDICTS
    if not reader_ok:
        findings.append("the independent reader did not approve")
    counts = gates_passed and reader_ok and bool(judgements) and all(j.approved for j in judgements) \
        and decision is not None
    ship_candidate = decision is not None and decision.decision == "ship-candidate"
    needs_owner = ship_candidate and gates_passed and chair_ok != reader_ok
    if needs_owner:
        findings.append("faculty split on a ship candidate: Illya decides")
    return FacultyVerdict(
        epoch_id=epoch_id, counts=counts, ships=counts and ship_candidate and chair_ok and reader_ok,
        needs_owner=needs_owner, decision=decision.decision if decision else None,
        judgements=judgements, findings=findings,
    )
