"""Lab tiers as chat rooms.

* Faculty review: the chair (Sonnet) and the independent reader (GLM) discuss a finished epoch in a
  room, so the deliberation is recorded and searchable. The room informs; it decides nothing. The
  verdict stays with the runner checks and ``independence.faculty_verdict``.
* Lab meeting: the PI, the researcher, and both validators on one phenomenon, moderated by an
  undergrad digest role so the moderator is cheap and authors no science.
"""

from __future__ import annotations

import json

from research.chat.room import Participant, RoomSpec
from research.epoch import EpochRecord

FACULTY_ROOM_MAX_TURNS = 4
LAB_MEETING_MAX_TURNS = 8


def _epoch_context(record: EpochRecord) -> str:
    lab = record.lab
    summary = {
        "outcome": record.outcome,
        "checks": [c.line() for c in record.checks],
        "card": record.card.statement if record.card else None,
        "card_refused": record.card.refused if record.card else None,
        "referees": [{"referee": r.referee, "artifact": r.artifact, "round": r.round, "verdict": r.verdict,
                      "objections": [f"{o.target}: {o.text}" for o in r.objections]} for r in lab.referees]
        if lab else [],
        "decision": lab.decision.model_dump(mode="json") if lab and lab.decision else None,
        "escalations": lab.escalations if lab else [],
    }
    return json.dumps(summary, indent=1, default=str)[:8000]


def faculty_room_spec(record: EpochRecord, *, budget_usd: float = 0.35) -> RoomSpec:
    return RoomSpec(
        title=f"Faculty review: {record.epoch_id}"[:200],
        topic=(f"Does the PI's decision on this epoch stand? Phenomenon: {record.spec.phenomenon}")[:4000],
        participants=[Participant(name="chair", role="review"), Participant(name="reader", role="faculty_reader")],
        policy="round_robin", max_turns=FACULTY_ROOM_MAX_TURNS, budget_usd=budget_usd, stop_on_consensus=True,
        context=_epoch_context(record), epoch_id=record.epoch_id,
        evidence_ids=sorted(record.pack.hit_ids())[:200] if record.pack else [],
    )


def lab_meeting_spec(topic: str, *, budget_usd: float = 0.5, context: str = "") -> RoomSpec:
    return RoomSpec(
        title=f"Lab meeting: {topic}"[:200], topic=topic,
        participants=[Participant(name="pi", role="pi"), Participant(name="researcher", role="solver"),
                      Participant(name="validator_a", role="validator_card"),
                      Participant(name="validator_b", role="validator_work")],
        policy="moderator", moderator_role="chat_digest", max_turns=LAB_MEETING_MAX_TURNS,
        budget_usd=budget_usd, context=context,
    )
