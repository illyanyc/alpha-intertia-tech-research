"""Epoch reviewer. Runs in its own process with no git token and no provider keys.

It reads the epoch record (with the runner-computed checks), asks the model for a proposal through
the service's review proxy, and writes ``reviews/{epoch_id}.json``. In phase one that file is the
end of the loop. The runner's checks override the model: a failed check is never marked passed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from research.epoch import EpochRecord
from research.models import ReviewProposal
from research.models_client import parse_json
from research.prompting import WORKER_AGENTS, PromptLibrary
from research.redact import redact

EDITABLE_PROMPTS = frozenset(f"{a}.md" for a in WORKER_AGENTS)


class ReviewModel(Protocol):
    async def complete(self, epoch_id: str, system: str, user: str) -> str: ...


MAX_OBJECTIONS = 8
MAX_BLOCKING = 12


def referee_lines(record: EpochRecord) -> list[dict]:
    """Each referee's verdict and objections (target and text), so a "card majored by validator_card" in the
    product path comes with the reasons a reviewer or developer can act on."""
    if record.lab is None:
        return []
    return [{"artifact": r.artifact, "round": r.round, "referee": r.referee, "verdict": r.verdict,
             "summary": r.summary[:600],
             "objections": [{"target": o.target, "text": o.text[:400]} for o in r.objections[:MAX_OBJECTIONS]]}
            for r in record.lab.referees]


def citation_blocking(record: EpochRecord) -> list[dict]:
    """The claims the citation checker blocked: the sentence, what it cited, and why."""
    if record.citations is None:
        return []
    out = []
    for claim in record.citations.claims:
        reasons = [f"{i.code}: {i.detail[:240]}" for i in claim.issues if i.severity == "block"]
        if reasons:
            out.append({"claim_id": claim.claim_id, "text": claim.text[:300], "cited": claim.citations[:8],
                        "inherited": claim.inherited, "reasons": reasons})
    return out[:MAX_BLOCKING]


def review_messages(lib: PromptLibrary, record: EpochRecord) -> tuple[str, str]:
    system = f"{lib.header}\n\n{lib.render('review')}"
    summary = {
        "epoch_id": record.epoch_id,
        "corpus": record.spec.corpus,
        "phenomenon": record.spec.phenomenon,
        "prompt_version": record.prompt_version,
        "outcome": record.outcome,
        "error": record.error,
        "checks": [c.model_dump() for c in record.checks],
        "evidence": {"support": len(record.pack.support), "contradict": len(record.pack.contradict),
                     "context": len(record.pack.context), "gaps": record.pack.gaps} if record.pack else None,
        "card": record.card.model_dump(mode="json") if record.card else None,
        "lean": record.lean.model_dump() if record.lean else None,
        "model_run": record.model.model_dump() if record.model else None,
        "product_path": record.path.model_dump() if record.path else None,
        "referees": referee_lines(record),
        "citation_blocking": citation_blocking(record),
        "spend_usd": round(sum(u.cost_usd for u in record.usage), 6),
    }
    prompts = {name: lib.template(name[:-3]) for name in sorted(EDITABLE_PROMPTS)}
    user = (
        f"Epoch record (runner-computed checks are final):\n{json.dumps(summary, indent=1, default=str)}\n\n"
        f"Current editable prompt bodies:\n{json.dumps(prompts, indent=1)}\n\n"
        "Return JSON matching ReviewProposal."
    )
    return system, user


def finalize(raw: ReviewProposal, record: EpochRecord, secrets: list[str] | None = None) -> ReviewProposal:
    """Enforce the rules the model cannot waive."""
    secrets = secrets or []
    passed = [c.line() for c in record.checks if c.passed]
    runner_failed = [c.line() for c in record.checks if not c.passed]
    passed_names = {c.name.casefold() for c in record.checks if c.passed}
    extra_failed = [f for f in raw.failed if not any(f.casefold().startswith(n) for n in passed_names)]
    edits = {
        name: redact(body, secrets)
        for name, body in raw.prompt_edits.items()
        if name in EDITABLE_PROMPTS and body.strip()
    }
    return ReviewProposal(
        epoch_id=record.epoch_id,
        passed=passed,
        failed=runner_failed + [redact(f, secrets) for f in extra_failed if f not in runner_failed],
        prompt_edits=edits,
        tool_notes=[redact(n, secrets) for n in raw.tool_notes],
        code_notes=[redact(n, secrets) for n in raw.code_notes],
        adopt=bool(raw.adopt and edits),
    )


async def run_review(model: ReviewModel, record: EpochRecord, lib: PromptLibrary | None = None,
                     *, attempts: int = 2) -> ReviewProposal:
    lib = lib or PromptLibrary()
    system, user = review_messages(lib, record)
    error = ""
    for _ in range(attempts):
        text = await model.complete(record.epoch_id, system, user + (f"\n\nRejected: {error}" if error else ""))
        try:
            raw = ReviewProposal.model_validate({**dict(parse_json(text)), "epoch_id": record.epoch_id})
            return finalize(raw, record)
        except (ValueError, TypeError) as exc:
            error = str(exc)[:1000]
    empty = ReviewProposal(epoch_id=record.epoch_id, passed=[], failed=[f"reviewer output invalid: {error}"],
                           prompt_edits={}, tool_notes=[], code_notes=[], adopt=False)
    return finalize(empty, record)


def write_proposal(out_dir: Path, proposal: ReviewProposal) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{proposal.epoch_id}.json"
    path.write_text(proposal.model_dump_json(indent=1) + "\n")
    return path
