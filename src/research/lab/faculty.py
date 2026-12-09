"""The faculty audit, run in the keyless reviewer process after the chair's ReviewProposal.

The independent reader (GLM, a family that authors nothing) reads the whole epoch through the
service's review proxy. The chair's approval is its proposal: no failed line means approve, any
failed line is a veto. The runner checks veto everything. ``independence.faculty_verdict`` combines
them; the verdict goes to ``reviews/{epoch_id}.faculty.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from research.epoch import EpochRecord
from research.lab.independence import Review, faculty_verdict
from research.models import FacultyReading, FacultyVerdict, ReviewProposal
from research.models_client import Routing, parse_json
from research.prompting import PromptLibrary
from research.redact import redact

READER_ROLE = "faculty_reader"
CHAIR_ROLE = "review"


class FacultyModel(Protocol):
    async def complete(self, epoch_id: str, system: str, user: str, *, role: str = CHAIR_ROLE) -> str: ...


def reader_messages(lib: PromptLibrary, record: EpochRecord, proposal: ReviewProposal) -> tuple[str, str]:
    lab = record.lab
    summary = {
        "epoch_id": record.epoch_id,
        "corpus": record.spec.corpus,
        "phenomenon": record.spec.phenomenon,
        "outcome": record.outcome,
        "checks": [c.line() for c in record.checks],
        "agenda": lab.agenda.model_dump(mode="json") if lab and lab.agenda else None,
        "card": record.card.model_dump(mode="json") if record.card else None,
        "model_run": record.model.model_dump(mode="json") if record.model else None,
        "product_path": record.path.model_dump(mode="json") if record.path else None,
        "referee_reports": [r.model_dump(mode="json") for r in lab.referees] if lab else [],
        "decision": lab.decision.model_dump(mode="json") if lab and lab.decision else None,
        "escalations": lab.escalations if lab else [],
        "chair_failed": proposal.failed,
        "citations": _citations(record),
        "spend_usd": round(sum(u.cost_usd for u in record.usage), 6),
        "spend_by_role": _spend_by_role(record),
    }
    system = f"{lib.header}\n\n{lib.render('faculty')}"
    user = (f"Finished epoch (runner checks are final):\n{json.dumps(summary, indent=1, default=str)}\n\n"
            "Return only JSON matching FacultyReading.")
    return system, user


def _citations(record: EpochRecord) -> dict[str, object] | None:
    """The citation agent's report: a faculty input, besides being the Citations gate."""
    report = record.citations
    if report is None:
        return None
    return {
        "passed": report.passed,
        "summary": report.summary(),
        "flagged": [{"claim": c.claim_id, "text": c.text[:300], "codes": sorted({i.code for i in c.issues}),
                     "support": c.support.label if c.support else None} for c in report.flagged()[:12]],
    }


def _spend_by_role(record: EpochRecord) -> dict[str, float]:
    out: dict[str, float] = {}
    for u in record.usage:
        out[u.role] = round(out.get(u.role, 0.0) + u.cost_usd, 6)
    return out


async def read_epoch(model: FacultyModel, record: EpochRecord, proposal: ReviewProposal,
                     lib: PromptLibrary, *, attempts: int = 2) -> FacultyReading | None:
    system, user = reader_messages(lib, record, proposal)
    error = ""
    for _ in range(attempts):
        text = await model.complete(record.epoch_id, system, user + (f"\n\nRejected: {error}" if error else ""),
                                    role=READER_ROLE)
        try:
            return FacultyReading.model_validate(parse_json(text))
        except (ValueError, TypeError) as exc:
            error = str(exc)[:1000]
    return None


async def run_faculty(model: FacultyModel, record: EpochRecord, proposal: ReviewProposal,
                      routing: Routing, lib: PromptLibrary | None = None) -> FacultyVerdict | None:
    """None when the epoch ran without the lab."""
    lab = record.lab
    if lab is None:
        return None
    reading = await read_epoch(model, record, proposal, lib or PromptLibrary())
    chair_model = routing.agents[CHAIR_ROLE].model
    reader_model = routing.agents[READER_ROLE].model
    chair = Review(reviewer="faculty chair", family=routing.family(chair_model),
                   verdict="accept" if not proposal.failed else "major")
    reader = Review(reviewer="faculty reader", family=routing.family(reader_model),
                    verdict="accept" if reading is not None and reading.approve else "reject")
    authors = {artifact: routing.family(model) for artifact, model in lab.authors.items()
               if artifact in ("card", "work")}
    verdict = faculty_verdict(epoch_id=record.epoch_id, checks=record.checks, referees=lab.referees,
                              authors=authors, decision=lab.decision, chair=chair, reader=reader, reading=reading)
    if reading is None:
        verdict.findings.append("faculty reader output invalid")
    verdict.findings = [redact(f, []) for f in verdict.findings]
    return verdict


def write_verdict(out_dir: Path, verdict: FacultyVerdict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{verdict.epoch_id}.faculty.json"
    path.write_text(verdict.model_dump_json(indent=1) + "\n")
    return path
