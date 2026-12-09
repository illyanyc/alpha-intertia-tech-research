"""Automated spot-check of concept extraction, in place of a human hand-check.

Before the stored extractions of one extractor model pass ``spot_check_over``, a validator-tier model from
a different family (``[agents.graph_audit]``) audits a random sample of ``spot_check_sample`` abstracts item
by item against the verbatim-quote rule:

* a concept is correct only if the abstract itself names it and its type fits;
* a relation is correct only if its quote is copied verbatim from the abstract (checked in code first) and
  that quote states this relation between these two concepts.

Precision is correct items over all items. At or above ``spot_check_min_precision`` the run continues and
the pass is recorded, so later (nightly) runs of the same model and ``extractor_ver`` do not audit again.
Below it, every extraction that model made is quarantined (builds ignore it) and extraction with that model
stops until the model or the extractor version changes, or ``reaudit`` is requested. Audit calls are charged
to the graph ledger like extraction calls.
"""

from __future__ import annotations

import asyncio
import random
import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from research.graph.concepts import (
    EXTRACTOR_VER,
    ROLE,
    AbstractConcepts,
    ConceptStore,
    ExtractionReport,
    ExtractionSettings,
    candidates,
    extract,
)
from research.graph.source import Work
from research.models_client import JSONRepairFailed, ModelClient, Routing
from research.spend import SpendError

AUDIT_ROLE = "graph_audit"

AUDIT_SYSTEM = """You audit concepts and relations another model extracted from one scientific abstract.

Judge every item against the abstract only:
- Concept item: correct only if the abstract itself names this concept (the same phrase or an obvious
  inflection of it) and the stated type fits. Background knowledge does not make a concept correct.
- Relation item: correct only if its quote is copied verbatim from the abstract and that quote states this
  relation between these two concepts. A true relation whose quote does not state it is wrong.

Return a verdict for every item id exactly once. Return only JSON."""


class ItemVerdict(BaseModel):
    item: str = Field(min_length=2, max_length=8)
    ok: bool
    reason: str = Field(default="", max_length=300)


class AuditReply(BaseModel):
    verdicts: list[ItemVerdict]


class AuditResult(BaseModel):
    run_id: str
    extractor_model: str
    auditor_model: str
    sample: int = 0
    items: int = 0
    correct: int = 0
    precision: float = 0.0
    passed: bool = False
    min_precision: float = 0.9


class CheckedReport(ExtractionReport):
    audit: AuditResult | None = None


class SpotCheckUnavailable(RuntimeError):
    """The auditor is missing or shares the extractor's family, so its verdict would not be independent."""


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def auditor_for(routing: Routing) -> tuple[str, str]:
    """(extractor model, auditor model); the two must come from known, different families."""
    if AUDIT_ROLE not in routing.agents:
        raise SpotCheckUnavailable(f"no [agents.{AUDIT_ROLE}] in config/models.toml")
    extractor, auditor = routing.agents[ROLE].model, routing.agents[AUDIT_ROLE].model
    fe, fa = routing.family(extractor), routing.family(auditor)
    if fe is None or fa is None or fe == fa:
        raise SpotCheckUnavailable(f"auditor {auditor} ({fa}) must come from a different known family than "
                                   f"extractor {extractor} ({fe})")
    return extractor, auditor


def audit_items(result: AbstractConcepts) -> list[tuple[str, str]]:
    items = [(f"C{i}", f'concept "{c.label}" ({c.type})') for i, c in enumerate(result.concepts)]
    items += [(f"R{i}", f'relation "{r.a}" {r.rel} "{r.b}"; quote: "{r.quote}"')
              for i, r in enumerate(result.relations)]
    return items


async def audit_one(models: ModelClient, epoch_id: str, work: Work, result: AbstractConcepts,
                    max_chars: int) -> tuple[int, int]:
    """(items, correct) for one abstract. Relations whose quote is not verbatim fail without a model call."""
    items = audit_items(result)
    body = _squash(work.abstract)
    failed_in_code = {f"R{i}" for i, r in enumerate(result.relations) if _squash(r.quote) not in body}
    ask = [(k, text) for k, text in items if k not in failed_in_code]
    if not ask:
        return len(items), 0
    expected = {k for k, _ in ask}

    def validate(reply: AuditReply) -> None:
        got = [v.item for v in reply.verdicts]
        if sorted(got) != sorted(expected):
            raise ValueError(f"return exactly one verdict per item id: {sorted(expected)}")

    user = (f"Abstract:\n{work.abstract[:max_chars]}\n\nItems:\n" + "\n".join(f"{k}: {text}" for k, text in ask))
    reply = await models.complete_json(epoch_id, AUDIT_ROLE, AUDIT_SYSTEM, user, AuditReply, validate=validate)
    return len(items), sum(1 for v in reply.verdicts if v.ok)


async def run_audit(works: dict[str, Work], store: ConceptStore, models: ModelClient, *, run_id: str,
                    extractor: str, auditor: str, cfg: ExtractionSettings) -> AuditResult:
    """Audit a random sample of this extractor's stored extractions. Raises SpendError at the cap."""
    pool = [w for w in store.ok_ids(extractor) if w in works]
    sample = random.Random(run_id).sample(pool, min(cfg.spot_check_sample, len(pool)))  # noqa: S311 - sampling
    result = AuditResult(run_id=run_id, extractor_model=extractor, auditor_model=auditor, sample=len(sample),
                         min_precision=cfg.spot_check_min_precision)
    epoch_id = f"graph:{run_id}"
    queue: asyncio.Queue[str] = asyncio.Queue()
    for wid in sample:
        queue.put_nowait(wid)

    async def worker() -> None:
        while True:
            try:
                wid = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                items, correct = await audit_one(models, epoch_id, works[wid], store.extraction(wid),
                                                 cfg.max_abstract_chars)
            except JSONRepairFailed:
                items, correct = len(audit_items(store.extraction(wid))), 0  # an unreadable verdict counts as wrong
            result.items += items
            result.correct += correct

    await asyncio.gather(*(worker() for _ in range(max(1, cfg.concurrency))))
    result.precision = round(result.correct / result.items, 4) if result.items else 0.0
    result.passed = bool(result.items) and result.precision >= cfg.spot_check_min_precision
    return result


def _merge(into: CheckedReport, part: ExtractionReport) -> None:
    into.candidates = max(into.candidates, part.candidates)
    into.attempted += part.attempted
    into.extracted += part.extracted
    into.failed += part.failed
    into.stopped = part.stopped or into.stopped


async def extract_checked(works: Sequence[Work], store: ConceptStore, models: ModelClient, *, run_id: str,
                          settings: ExtractionSettings | None = None, limit: int | None = None,
                          reaudit: bool = False) -> CheckedReport:
    """Incremental extraction with the automated spot-check gate. Never raises at the spend cap."""
    cfg = settings or ExtractionSettings()
    extractor = models.routing.agents[ROLE].model
    report = CheckedReport(run_id=run_id, candidates=len(candidates(works, store, cfg)))
    epoch_id = f"graph:{run_id}"

    async def finish() -> CheckedReport:
        report.spend_usd = round((await models.ledger.budget(epoch_id)).epoch_usd_spent, 6)
        return report

    last = store.latest_audit(extractor)
    if last is not None and not last["passed"] and not reaudit:
        report.stopped = (f"spot-check failed for {extractor} (precision {last['precision']:.0%}); extraction "
                          "stays stopped until the model or extractor version changes, or a re-audit")
        return await finish()
    needed = (last is None or not last["passed"]) and \
        len(store.done()) + min(report.candidates, limit if limit is not None else report.candidates) \
        > cfg.spot_check_over
    if needed:
        try:
            _, auditor = auditor_for(models.routing)
        except SpotCheckUnavailable as exc:
            report.stopped = f"spot-check unavailable: {exc}"
            return await finish()
        missing = cfg.spot_check_sample - len(store.ok_ids(extractor))
        if missing > 0:
            part = await extract(works, store, models, run_id=run_id, settings=cfg, limit=missing, sample_seed=run_id)
            _merge(report, part)
            if part.stopped:
                return await finish()
        try:
            audit = await run_audit({w.work_id: w for w in works}, store, models, run_id=run_id,
                                    extractor=extractor, auditor=auditor, cfg=cfg)
        except SpendError as exc:
            report.stopped = f"spend cap during the spot-check: {exc}"
            return await finish()
        store.save_audit({**audit.model_dump(), "extractor_ver": EXTRACTOR_VER})
        report.audit = audit
        if not audit.passed:
            n = store.quarantine(extractor)
            report.stopped = (f"spot-check failed: precision {audit.precision:.0%} < "
                              f"{cfg.spot_check_min_precision:.0%} on {audit.sample} abstracts; "
                              f"{n} extractions by {extractor} quarantined")
            return await finish()
    if limit is not None:
        limit = max(0, limit - report.attempted)
    _merge(report, await extract(works, store, models, run_id=run_id, settings=cfg, limit=limit))
    return await finish()
