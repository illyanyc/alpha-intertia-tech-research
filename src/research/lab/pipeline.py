"""The epoch with the lab tiers. Used by ``EpochRunner`` when ``[lab] enabled = true``.

    hold        PI decision + faculty, before any worker runs
    PI          -> Agenda
    undergrads  -> EvidencePack (quote-match failure: rerun on the tier fallback)
    researcher  -> MechanismCard
    Validator A -> RefereeReport on the card; one revision; the PI may buy one rewrite
    postdocs    -> formalizer, Lean gate (critical claims may escalate), blinded notebook, ProductPath
    Validator B -> RefereeReport on the notebook and product path (skipped on a refused card)
    rooms       the PI closes the epoch's rooms (opened in its agenda or by any agent) and reads them
    PI          -> EpochDecision (its hold is released just before the call)

The faculty verdict is written later by the keyless reviewer process (``research-reviewer``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from research.agents.base import AgentDeps
from research.agents.engineering import GateSummary, run_engineering
from research.agents.lean import run_formalizer
from research.agents.research import run_research
from research.agents.solver import run_solver
from research.chat.handoffs import HandoffLog
from research.checks import check_pack, check_refusal, compute_checks
from research.lab.agents import (
    latest_reports,
    park_if_incomplete,
    revision_task,
    run_agenda,
    run_decision,
    run_referee,
)
from research.lab.escalation import (
    EscalationBudget,
    card_rewrite_wanted,
    lean_next,
    needs_revision,
    research_rerun_model,
)
from research.lab.lean_batch import LeanBatchQueue, LeanJob
from research.models import LabRecord, MechanismCard, ProductPath, RefereeReport
from research.scratch import Scratch
from research.spend import Reservation
from research.store import Store

if TYPE_CHECKING:
    from research.epoch import EpochRecord, EpochRunner, EpochSpec

PI = "pi"


async def run_lab_stages(
    runner: EpochRunner, deps: AgentDeps, spec: EpochSpec, record: EpochRecord, scratch: Scratch,
    handoffs: HandoffLog, lean_queue: LeanBatchQueue | None = None,
) -> None:
    ledger, routing = deps.models.ledger, deps.models.routing
    lab = record.lab = LabRecord()
    pi_hold: Reservation | None = None
    faculty_hold: Reservation | None = None
    try:
        pi_hold = await ledger.hold(deps.epoch_id, "pi-decision", routing.lab.pi_decision_hold_usd)
        faculty_hold = await ledger.hold(deps.epoch_id, "faculty", routing.lab.faculty_hold_usd)
        escalation = EscalationBudget(routing, ledger, deps.epoch_id)

        if spec.seed_epoch:
            report = await _seeded(runner, deps, spec, record, lab)
            card = record.card
            await runner._stage(scratch, "agenda", lab.agenda)
            await runner._stage(scratch, "pack", record.pack)
        else:
            lab.agenda = await run_agenda(deps, spec.corpus, spec.phenomenon)
            await runner._stage(scratch, "agenda", lab.agenda)
            await handoffs.record(PI, "research", lab.agenda, record.usage)

            record.pack = await run_research(deps, spec.corpus, spec.phenomenon, agenda=lab.agenda.question)
            pack_check = await check_pack(record.pack, runner.store)
            if fallback := research_rerun_model(routing, pack_check.passed):
                lab.notes.append(f"research rerun on {fallback}: {pack_check.detail}")
                record.pack = await run_research(deps, spec.corpus, spec.phenomenon, model=fallback,
                                                 agenda=lab.agenda.question)
            await runner._stage(scratch, "pack", record.pack)
            await handoffs.record("research", "solver", record.pack, record.usage)

            card, report = await _card_with_referee(deps, record, lab, handoffs, escalation, runner.store)
            record.card = card
        await runner._stage(scratch, "card", card)

        if report.verdict == "reject":
            lab.notes.append(f"card line ended: Validator A {report.verdict} after revision")
            record.path = ProductPath(refused=True, artifact="", already_exists=[], next_experiment="",
                                      claims_refused=[f"card {report.verdict}ed by {report.referee}"],
                                      who_it_is_for="", risks=[])
            record.outcome = "blocked"
        elif card.refused:
            record.path = await run_engineering(deps, card, record.pack, GateSummary())
            await handoffs.record("solver", "engineering", card, record.usage)
            record.outcome = "refused"
        else:
            # A card still "major" after its revision is computed anyway: on a computational sub-question the
            # notebook's numbers are what answer the referee, and a card no referee approved can never ship.
            unapproved = needs_revision(report)
            if unapproved:
                lab.notes.append(f"Validator A {report.verdict} after revision: computed anyway, cannot ship")
            await _postdoc_stages(runner, deps, spec, record, scratch, handoffs, escalation, lean_queue)
            if unapproved and record.outcome == "matched":
                record.outcome = "blocked"

        await runner.close_rooms(record)
        if pi_hold is not None:
            await ledger.release(pi_hold)
            pi_hold = None
        budget = await ledger.budget(deps.epoch_id)
        checks = await compute_checks(pack=record.pack, card=record.card, lean=record.lean, model=record.model,
                                      path=record.path, budget=budget, store=runner.store)
        lab.decision = await run_decision(deps, agenda=lab.agenda, card=record.card,
                                          referees=latest_reports(lab.referees), checks=checks,
                                          model_run=record.model, corpus=spec.corpus, phenomenon=spec.phenomenon,
                                          rooms=record.rooms, rooms_refused=record.rooms_refused)
        if lab.decision is not None and lab.decision.decision == "kill" and runner.core_progress is not None:
            progress = runner.core_progress(spec.corpus)
            lab.decision = park_if_incomplete(lab.decision, progress)
            if lab.decision is not None and lab.decision.decision == "parked":
                lab.parked_at = progress
        await runner._stage(scratch, "decision", lab.decision)
        await handoffs.record(PI, "faculty", lab.decision, record.usage)
        lab.escalations = list(escalation.used)
    finally:
        for hold in (pi_hold, faculty_hold):
            if hold is not None:
                await ledger.release(hold)


async def _seeded(runner: EpochRunner, deps: AgentDeps, spec: EpochSpec, record: EpochRecord,
                  lab: LabRecord) -> RefereeReport:
    """Take the seed epoch's agenda, pack, card and card referees. A card on the same question that no referee
    rejected can be re-certified (a "major" card is computed anyway, as in a normal epoch). ``seed_task`` first
    buys one solver revision of the seed card (for example an explicit prediction it lacked), refereed once."""
    load = getattr(runner.sink, "load", None)
    seed = await load(spec.seed_epoch) if load is not None else None
    if seed is None or seed.lab is None or seed.lab.agenda is None or seed.pack is None or seed.card is None:
        raise ValueError(f"seed epoch {spec.seed_epoch} has no saved lab agenda, pack and card")
    if (seed.spec.corpus, seed.spec.phenomenon) != (spec.corpus, spec.phenomenon):
        raise ValueError(f"seed epoch {spec.seed_epoch} asked a different question")
    if seed.card.refused:
        raise ValueError(f"seed epoch {spec.seed_epoch} refused its card; there is nothing to certify")
    cards = [r for r in seed.lab.referees if r.artifact == "card"]
    if not cards or cards[-1].verdict == "reject":
        raise ValueError(f"seed epoch {spec.seed_epoch} has no card that Validator A let through")
    lab.agenda, record.pack, record.card = seed.lab.agenda, seed.pack, seed.card
    lab.referees.extend(cards)
    author = seed.lab.authors.get("card") or deps.models.routing.agents["solver"].model
    lab.authors["card"] = author
    lab.notes.append(f"re-certification of {spec.seed_epoch}: its agenda, pack and card are reused")
    if not spec.seed_task:
        return cards[-1]
    task = (f"PI question: {lab.agenda.question}\n\nRevise this card and return the whole revised card. "
            f"Keep everything that stands; change only what the request below needs.\n\nCard:\n"
            f"{seed.card.model_dump_json(indent=1)}\n\nRequest:\n{spec.seed_task}")
    record.card = await run_solver(deps, record.pack, task=task)
    report = await _referee(deps, record, record.card, author, cards[-1].round + 1, runner.store)
    lab.referees.append(report)
    lab.notes.append(f"seed card revised once on request: {spec.seed_task[:200]}")
    return report


async def _referee(deps: AgentDeps, record: EpochRecord, card: MechanismCard, author: str,
                   round_: int, store: Store) -> RefereeReport:
    """Validator A sees the checks that exist at card time: the pack's quote match and the refusal shape."""
    checks = [await check_pack(record.pack, store), check_refusal(card)]
    return await run_referee(deps, "validator_card", "card", card=card, pack=record.pack, checks=checks,
                             author_model=author, round_=round_)


async def _card_with_referee(
    deps: AgentDeps, record: EpochRecord, lab: LabRecord, handoffs: HandoffLog, escalation: EscalationBudget,
    store: Store,
) -> tuple[MechanismCard, RefereeReport]:
    routing = deps.models.routing
    question = f"PI question: {lab.agenda.question}" if lab.agenda else None
    author = routing.agents["solver"].model
    card = await run_solver(deps, record.pack, task=question)
    report = await _referee(deps, record, card, author, 1, store)
    lab.referees.append(report)
    await handoffs.record("solver", "validator_card", card, record.usage)
    await handoffs.record("validator_card", PI, report, record.usage)
    for _ in range(routing.lab.card_revisions):
        if not needs_revision(report):
            break
        card = await run_solver(deps, record.pack, task=revision_task(lab.agenda, report))
        report = await _referee(deps, record, card, author, report.round + 1, store)
        lab.referees.append(report)
        await handoffs.record("validator_card", PI, report, record.usage)
    if card_rewrite_wanted(lab.agenda, report) and (model := await escalation.take("card rewrite")):
        author = model
        card = await run_solver(deps, record.pack, task=revision_task(lab.agenda, report), model=model)
        report = await _referee(deps, record, card, author, report.round + 1, store)
        lab.referees.append(report)
        await handoffs.record("validator_card", PI, report, record.usage)
    lab.authors["card"] = author
    return card, report


async def _postdoc_stages(
    runner: EpochRunner, deps: AgentDeps, spec: EpochSpec, record: EpochRecord, scratch: Scratch,
    handoffs: HandoffLog, escalation: EscalationBudget, lean_queue: LeanBatchQueue | None,
) -> None:
    routing, lab = deps.models.routing, record.lab
    card = await run_formalizer(deps, record.card)
    await handoffs.record("formalizer", "lean", card, record.usage)
    card, record.lean = await runner.gates.lean(deps, card)
    card = await _lean_escalation(runner, deps, record, card, escalation, lean_queue)
    locked = [c for c in card.math_claims if c.kind == "pure_math" and c.lean_statement]
    if record.lean is not None and locked and all(c.status == "proved" for c in locked):
        record.lean = record.lean.model_copy(update={"ok": True})
    record.card = card
    await runner._stage(scratch, "card_locked", card)
    await handoffs.record("lean", "modeling", card.model_copy(update={"predictions": {}}), record.usage)

    record.model = await runner.gates.model(deps, card)
    await runner._stage(scratch, "model_run", record.model)
    await handoffs.record("modeling", "engineering", record.model, record.usage)
    record.path = await run_engineering(
        deps, card, record.pack, GateSummary(lean=record.lean, model=record.model),
        research=lambda q: runner._engineering_callback(deps, spec.corpus, q, record, handoffs),
    )
    await runner._stage(scratch, "path", record.path)
    lab.authors["work"] = routing.agents["modeling"].model

    report = await run_referee(deps, "validator_work", "work", card=card, pack=record.pack,
                               checks=await compute_checks(pack=record.pack, card=card, lean=record.lean,
                                                           model=record.model, path=record.path, budget=None,
                                                           store=runner.store),
                               author_model=lab.authors["work"], model_run=record.model, path=record.path)
    lab.referees.append(report)
    await handoffs.record("engineering", "validator_work", record.path, record.usage)
    await handoffs.record("validator_work", PI, report, record.usage)
    record.outcome = "matched" if (record.model.matched and not record.path.refused) else "blocked"


async def _lean_escalation(
    runner: EpochRunner, deps: AgentDeps, record: EpochRecord, card: MechanismCard, escalation: EscalationBudget,
    lean_queue: LeanBatchQueue | None,
) -> MechanismCard:
    """Failed locked claims go to the Leanstral queue when the batch is on; with it off, a claim the
    PI marked critical gets one attempt on the escalation model."""
    batch, lab = deps.models.routing.lean_batch, record.lab
    failed = [c for c in card.math_claims if c.kind == "pure_math" and c.status == "failed" and c.lean_statement]
    if not failed:
        return card
    if batch.enabled and lean_queue is not None:
        added = lean_queue.add([LeanJob(epoch_id=deps.epoch_id, claim=c.english, statement=c.lean_statement or "")
                                for c in failed])
        lab.lean_batch_queued.extend(j.statement for j in added)
        return card
    critical = set(lab.agenda.critical_claims if lab.agenda else [])
    targets = [c for c in failed if c.english in critical]
    step = lean_next(first_pass_ok=False, batch_enabled=False, batch_tried=False, batch_ok=False,
                     critical=bool(targets), escalated=bool(escalation.used))
    if step != "escalate" or not (model := await escalation.take("critical Lean claim")):
        return card
    sub, sub_lean = await runner.gates.lean(deps, card.model_copy(update={"math_claims": targets}), model=model)
    proved = {c.lean_statement for c in sub.math_claims if c.status == "proved"}
    if proved:
        lab.notes.append(f"{len(proved)} critical claim(s) proved on {model}")
    if record.lean is not None and sub_lean.claims:
        redone = {c.statement_sha256 for c in sub_lean.claims}
        record.lean = record.lean.model_copy(update={
            "claims": [*(c for c in record.lean.claims if c.statement_sha256 not in redone), *sub_lean.claims],
            "files": [*record.lean.files, *sub_lean.files],
        })
    return card.model_copy(update={"math_claims": [
        c.model_copy(update={"status": "proved"}) if c.status == "failed" and c.lean_statement in proved else c
        for c in card.math_claims
    ]})
