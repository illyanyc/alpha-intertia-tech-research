"""The epoch runner: the handoff order and the one failure rule.

    research    -> EvidencePack
    solver      -> MechanismCard or refused
    formalizer  -> locks lean_statement on each pure_math claim
    gates.lean  -> sandboxed Lean check of locked statements
    gates.model -> blinded notebook run (skipped when refused)
    engineering -> ProductPath (refused unless the rule allows it)
    ledger      -> ClaimLedger: every claim with its evidence, checks, and verifier (research.ledger);
                   a matched epoch whose product path rests on a failed claim is blocked

After the stages, the citation agent checks every artifact the epoch produced; its report is the
``Citations`` gate, and a matched epoch whose citations fail is blocked, like a failed Lean or model
check. The agent also runs after each stage handoff (through the handoff log).

With ``[lab] enabled = true`` the runner uses the lab pipeline instead (``research.lab.pipeline``):
a PI agenda and decision, cross-family referees on the card and on the notebook and product path,
and the escalation rules. The faculty verdict comes later from the reviewer process.

With a room broker, agents may open chat rooms during the epoch (``research.chat.broker``); the PI
opens the initial ones in its agenda. Rooms run beside the stages and never feed a stage's prompt.
The PI closes them before its decision and reads their outcomes; any room still open when the
epoch ends is stopped then, and every outcome is kept on the record.

One epoch at a time. Scratch is exported into the record at the end, then wiped. The manifest
keeps hashes and pointers, never prompt text or raw completions; traces go to the trace sink.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, Field

from research.agents.base import AgentDeps
from research.agents.engineering import GateSummary, run_engineering
from research.agents.lean import run_formalizer
from research.agents.research import run_research
from research.agents.solver import run_solver
from research.chat.broker import RoomBroker
from research.chat.handoffs import HandoffLog
from research.chat.models import RoomOutcome
from research.chat.service import ConversationService
from research.checks import CheckResult, compute_checks, unmatched_quotes
from research.citations.models import CitationReport
from research.discovery.service import DiscoveryService
from research.graph.service import GraphService
from research.lab.lean_batch import LeanBatchQueue
from research.lab.pipeline import run_lab_stages
from research.ledger import CitationVerdicts, ClaimLedger, build_ledger, check_ledger
from research.library_tools import Library
from research.memory import VectorMemory, make_lesson
from research.models import (
    Budget,
    CoreProgress,
    Corpus,
    EvidencePack,
    LabRecord,
    LeanResult,
    MechanismCard,
    ModelRun,
    ProductPath,
    utcnow,
)
from research.models_client import Completion, ModelClient, Routing
from research.prompting import PromptBudgetExceeded, PromptLibrary
from research.scratch import Scratch, sha256_json
from research.spend import SpendError
from research.store import Store

if TYPE_CHECKING:
    from research.citations.agent import CitationAgent

log = logging.getLogger("research.epoch")

Outcome = Literal["refused", "matched", "blocked", "budget", "error"]
Observer = Callable[[str, str, dict], Awaitable[None]]  # (epoch_id, kind, payload)


class EpochSpec(BaseModel):
    corpus: Corpus
    phenomenon: str = Field(min_length=3, max_length=4000)
    epoch_id: str | None = None
    config_name: str | None = None
    # Where the epoch runs: "cloud" (this process) or a registered worker's name. None: the dashboard default.
    target: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9-]{0,39}$")
    # Re-certify an earlier epoch's card: reuse its agenda, pack and accepted card, and run only the
    # formalizer, Lean, notebook, product and work-referee stages (lab mode only).
    seed_epoch: str | None = Field(default=None, pattern=r"^\d{8}T\d{6}Z-[0-9a-f]{6}$")
    # With a seed: one solver revision of the seed card first (refereed once), e.g. an explicit prediction it lacked.
    seed_task: str | None = Field(default=None, min_length=10, max_length=1500)
    # Exploratory run on the open models only, while a provider is blocked for billing (research.billing):
    # flagged on the card and never a ship candidate.
    degraded: bool = False


class UsageLine(BaseModel):
    role: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


class EpochRecord(BaseModel):
    epoch_id: str
    spec: EpochSpec
    prompt_version: int
    git_rev: str
    started_at: datetime
    finished_at: datetime | None = None
    outcome: Outcome | None = None
    error: str | None = None
    pack: EvidencePack | None = None
    card: MechanismCard | None = None
    lean: LeanResult | None = None
    model: ModelRun | None = None
    path: ProductPath | None = None
    budget: Budget | None = None
    usage: list[UsageLine] = Field(default_factory=list)
    checks: list[CheckResult] = Field(default_factory=list)
    trace_key: str | None = None
    scratch_sha256: str | None = None
    lab: LabRecord | None = None
    ledger: ClaimLedger | None = None
    citations: CitationReport | None = None
    rooms: list[RoomOutcome] = Field(default_factory=list)
    rooms_refused: list[str] = Field(default_factory=list)


class EpochManifest(BaseModel):
    """What goes to git or the records store: hashes and outcome lines, no prompt text."""

    epoch_id: str
    corpus: Corpus
    phenomenon: str
    prompt_version: int
    git_rev: str
    outcome: Outcome | None
    evidence_ids: list[str]
    card_sha256: str | None
    card_refused: bool | None
    notebook_sha256: str | None
    lean_status: list[str]
    model_ids: list[str]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    trace_key: str | None
    scratch_sha256: str | None
    finished_at: datetime | None
    checks: list[str] = Field(default_factory=list)
    ledger_sha256: str | None = None
    claim_status: dict[str, int] = Field(default_factory=dict)


class Gates(Protocol):
    async def lean(self, deps: AgentDeps, card: MechanismCard,
                   model: str | None = None) -> tuple[MechanismCard, LeanResult]: ...
    async def model(self, deps: AgentDeps, card: MechanismCard) -> ModelRun: ...


class UnconfiguredGates:
    """Used until a sandbox is wired in. Nothing is proved or computed, so nothing ships."""

    async def lean(self, deps: AgentDeps, card: MechanismCard,
                   model: str | None = None) -> tuple[MechanismCard, LeanResult]:
        locked = [c for c in card.math_claims if c.kind == "pure_math" and c.lean_statement]
        return card, LeanResult(required=bool(locked), files=[], ok=False,
                                log_excerpt="sandbox not configured; locked statements stay unverified")

    async def model(self, deps: AgentDeps, card: MechanismCard) -> ModelRun:
        return ModelRun(required=True, notebook="", library="", predicted={}, observed={}, matched=False,
                        log_excerpt="modeling gate not configured")


class RecordSink(Protocol):
    def trace_key(self, epoch_id: str) -> str: ...
    async def save(self, record: EpochRecord, manifest: EpochManifest, trace: dict) -> str: ...
    async def recent_manifests(self, phenomenon: str, limit: int) -> list[EpochManifest]: ...


class LocalRecordSink:
    """Records and manifests under ``state/records``; traces under ``state/traces`` (the local
    stand-in for the private Spaces ``traces/`` prefix). Nothing here is committed to git."""

    def __init__(self, root: Path) -> None:
        self.records = root / "records"
        self.traces = root / "traces"

    def trace_key(self, epoch_id: str) -> str:
        return f"traces/{epoch_id}.json"

    async def save(self, record: EpochRecord, manifest: EpochManifest, trace: dict) -> str:
        self.records.mkdir(parents=True, exist_ok=True)
        self.traces.mkdir(parents=True, exist_ok=True)
        trace_key = self.trace_key(record.epoch_id)
        (self.traces / f"{record.epoch_id}.json").write_text(json.dumps(trace, default=str))
        (self.records / f"{record.epoch_id}.record.json").write_text(record.model_dump_json(indent=1))
        (self.records / f"{record.epoch_id}.manifest.json").write_text(manifest.model_dump_json(indent=1))
        return trace_key

    async def update_record(self, record: EpochRecord) -> None:
        """Rewrite a saved record (the citation sweep adds its report). The manifest is unchanged."""
        self.records.mkdir(parents=True, exist_ok=True)
        (self.records / f"{record.epoch_id}.record.json").write_text(record.model_dump_json(indent=1))

    async def load(self, epoch_id: str) -> EpochRecord | None:
        path = self.records / f"{epoch_id}.record.json"
        return EpochRecord.model_validate_json(path.read_text()) if path.exists() else None

    async def list_records(self, limit: int = 50) -> list[EpochRecord]:
        if not self.records.exists():
            return []
        files = sorted(self.records.glob("*.record.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [EpochRecord.model_validate_json(p.read_text()) for p in files[:limit]]

    async def recent_manifests(self, phenomenon: str, limit: int = 3) -> list[EpochManifest]:
        if not self.records.exists():
            return []
        out = []
        for p in sorted(self.records.glob("*.manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            m = EpochManifest.model_validate_json(p.read_text())
            if m.phenomenon == phenomenon:
                out.append(m)
            if len(out) >= limit:
                break
        return out


def git_revision(repo: Path) -> str:
    """Read HEAD without spawning git."""
    head = repo / ".git" / "HEAD"
    if not head.exists():
        return "unknown"
    ref = head.read_text().strip()
    if not ref.startswith("ref: "):
        return ref[:40]
    name = ref[5:]
    loose = repo / ".git" / name
    if loose.exists():
        return loose.read_text().strip()[:40]
    packed = repo / ".git" / "packed-refs"
    if packed.exists():
        for line in packed.read_text().splitlines():
            if line.endswith(" " + name):
                return line.split()[0][:40]
    return "unknown"


def new_epoch_id() -> str:
    return f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"


def failure_lines(manifests: list[EpochManifest]) -> list[str]:
    return [
        f"epoch {m.epoch_id} (prompt v{m.prompt_version}): outcome {m.outcome}; "
        f"card {'refused' if m.card_refused else (m.card_sha256 or 'none')[:12]}; lean {','.join(m.lean_status) or '-'}"
        for m in manifests
    ]


def build_manifest(record: EpochRecord) -> EpochManifest:
    return EpochManifest(
        epoch_id=record.epoch_id,
        corpus=record.spec.corpus,
        phenomenon=record.spec.phenomenon,
        prompt_version=record.prompt_version,
        git_rev=record.git_rev,
        outcome=record.outcome,
        evidence_ids=sorted(record.pack.hit_ids()) if record.pack else [],
        card_sha256=sha256_json(record.card.model_dump(mode="json")) if record.card else None,
        card_refused=record.card.refused if record.card else None,
        notebook_sha256=sha256_json(record.model.notebook) if record.model and record.model.notebook else None,
        lean_status=[c.status for c in record.card.math_claims] if record.card else [],
        model_ids=sorted({u.model for u in record.usage}),
        input_tokens=sum(u.input_tokens for u in record.usage),
        output_tokens=sum(u.output_tokens for u in record.usage),
        cost_usd=round(sum(u.cost_usd for u in record.usage), 6),
        trace_key=record.trace_key,
        scratch_sha256=record.scratch_sha256,
        finished_at=record.finished_at,
        checks=[c.line() for c in record.checks],
        ledger_sha256=sha256_json(record.ledger.model_dump(mode="json")) if record.ledger else None,
        claim_status=record.ledger.counts() if record.ledger else {},
    )


DEGRADED_NOTE = "degraded/exploratory: open models only while a provider is blocked for billing; never a ship candidate"


def no_ship(record: EpochRecord) -> None:
    """A degraded epoch's PI decision can be continue, kill or parked, never ship-candidate."""
    if record.lab is None:
        return
    if DEGRADED_NOTE not in record.lab.notes:
        record.lab.notes.append(DEGRADED_NOTE)
    decision = record.lab.decision
    if decision is not None and decision.decision == "ship-candidate":
        rationale = f"[degraded epoch: ship-candidate downgraded] {decision.rationale}"[:3000]
        record.lab.decision = decision.model_copy(update={"decision": "continue", "rationale": rationale})


@dataclass
class EpochRunner:
    store: Store
    models: ModelClient
    prompts: PromptLibrary
    sink: RecordSink
    scratch_root: Path
    repo_dir: Path = Path(".")
    gates: Gates = field(default_factory=UnconfiguredGates)
    memory: VectorMemory | None = None
    observer: Observer | None = None
    discovery: DiscoveryService | None = None
    conversations: ConversationService | None = None
    lean_queue: LeanBatchQueue | None = None
    citations: CitationAgent | None = None
    graph: GraphService | None = None
    rooms: RoomBroker | None = None
    # corpus -> its bulk crawl's core progress (None: no crawl); a kill is parked while the core is incomplete.
    core_progress: Callable[[str], CoreProgress | None] | None = None
    # The routing for degraded epochs (research.billing.degraded_routing); None: degraded epochs are refused.
    degraded_routing: Callable[[], Routing] | None = None
    base_routing: Routing | None = None

    @property
    def lab_enabled(self) -> bool:
        return self.models.routing.lab.enabled

    async def _notify(self, epoch_id: str, kind: str, payload: dict) -> None:
        if self.observer is not None:
            await self.observer(epoch_id, kind, payload)

    async def _stage(self, scratch: Scratch, name: str, obj: BaseModel) -> None:
        await scratch.put_stage(name, obj)
        await self._notify(scratch.epoch_id, "stage", {"stage": name, "data": obj.model_dump(mode="json")})

    async def run(self, spec: EpochSpec) -> EpochRecord:
        if not spec.degraded:
            return await self._run(spec)
        if self.degraded_routing is None:
            raise ValueError("degraded epochs need a [degraded] routing")
        # One epoch runs at a time, so swapping the shared client's routing reaches every epoch-scoped call
        # (agents, citation checks) without threading a second client through them.
        base, self.models.routing = self.models.routing, self.degraded_routing()
        try:
            return await self._run(spec)
        finally:
            self.models.routing = base

    async def _run(self, spec: EpochSpec) -> EpochRecord:
        epoch_id = spec.epoch_id or new_epoch_id()
        record = EpochRecord(
            epoch_id=epoch_id, spec=spec, prompt_version=self.prompts.version,
            git_rev=git_revision(self.repo_dir), started_at=utcnow(),
        )
        await self.models.ledger.start_epoch(epoch_id)
        await self._notify(epoch_id, "started", {"corpus": spec.corpus, "phenomenon": spec.phenomenon})
        lessons = await self.memory.recent_lessons(spec.corpus) if self.memory else []
        prior = failure_lines(await self.sink.recent_manifests(spec.phenomenon, 3))
        deps = AgentDeps(epoch_id=epoch_id, store=self.store, models=self.models, prompts=self.prompts,
                         lessons=lessons, prior_failures=prior, discovery=self.discovery, graph=self.graph,
                         rooms=self.rooms, library=Library(self.store), pack_of=lambda: record.pack)
        handoffs = HandoffLog(self.conversations, epoch_id, spec.phenomenon,
                              listener=self.citations.on_handoff if self.citations else None)

        async with Scratch(self.scratch_root, epoch_id) as scratch:
            async def trace(c: Completion) -> None:
                record.usage.append(UsageLine(role=c.role, model=c.model, input_tokens=c.input_tokens,
                                              output_tokens=c.output_tokens, cost_usd=c.cost_usd))
                await scratch.add_trace(c.role, "completion", c.model_dump())
                await self._notify(epoch_id, "completion", c.model_dump(exclude={"text"}))

            async def trace_tool(kind: str, payload: dict) -> None:
                await scratch.add_trace(str(payload.get("role") or "library"), f"library_{kind}", payload)
                await self._notify(epoch_id, "library", {"kind": kind, **payload})

            deps.trace_tool = trace_tool
            self.models.set_trace(trace)
            # A worker's remote ledger has no caps object; the central API's epochs carry the limit.
            minutes = getattr(getattr(self.models.ledger, "caps", None), "epoch_minutes", None)
            wall = asyncio.timeout(minutes * 60 if minutes else None)
            try:
                async with wall:
                    if self.lab_enabled:
                        await run_lab_stages(self, deps, spec, record, scratch, handoffs, self.lean_queue)
                    else:
                        await self._stages(deps, spec, record, scratch, handoffs)
            except TimeoutError as exc:
                # A stage that keeps going (slow models, retries) would otherwise hold the queue and every
                # deploy, which waits for the running epoch, for hours.
                record.outcome, record.error = "error", (
                    f"wall-clock limit: the epoch ran past {minutes:g} minutes" if wall.expired()
                    else f"{type(exc).__name__}: {exc}"[:2000])
            except (SpendError, PromptBudgetExceeded) as exc:
                record.outcome, record.error = "budget", f"{type(exc).__name__}: {exc}"
            except asyncio.CancelledError:
                record.outcome, record.error = "error", "cancelled from the dashboard"
            except Exception as exc:  # noqa: BLE001 - the record must capture any stage failure
                record.outcome, record.error = "error", f"{type(exc).__name__}: {exc}"[:2000]
            deps.admit([])  # sources found before research built the pack join it now
            if spec.degraded:
                no_ship(record)
            await self.close_rooms(record, wait_s=0 if record.outcome in ("error", "budget") else None)
            try:
                if self.citations is not None:
                    record.citations = await self.citations.check_epoch(record)
            except asyncio.CancelledError:
                record.outcome, record.error = "error", "cancelled from the dashboard"
            finally:
                self.models.set_trace(None)
            if record.outcome == "matched" and record.citations is not None and not record.citations.passed:
                record.outcome = "blocked"
            record.budget = await self.models.ledger.budget(epoch_id)
            unmatched = await unmatched_quotes(record.pack, self.store) if record.pack is not None else None
            try:
                record.ledger = self.claim_ledger(record, unmatched)
            except ValueError as exc:  # fail closed: no ledger fails the Ledger check
                record.error = (record.error or "") + f" claim ledger: {exc}"[:500]
            ledger_check = check_ledger(record.ledger, record.card, record.path)
            if record.outcome == "matched" and not ledger_check.passed:
                record.outcome = "blocked"
            record.checks = await compute_checks(
                pack=record.pack, card=record.card, lean=record.lean, model=record.model, path=record.path,
                budget=record.budget, store=self.store, day_usd=(await self.models.ledger.totals())["day_usd"],
                unmatched=unmatched, ledger=ledger_check,
                citations=record.citations, citations_required=self.citations is not None,
            )
            record.finished_at = utcnow()
            exported = await scratch.export()
            record.scratch_sha256 = sha256_json(exported)
        record.trace_key = self.sink.trace_key(epoch_id)
        await self.sink.save(record, build_manifest(record), exported)
        Scratch(self.scratch_root, epoch_id).wipe()
        await self.after_manifest(record, [c.line() for c in record.checks if not c.passed])
        await self._notify(epoch_id, "finished", {"outcome": record.outcome, "error": record.error})
        await self.record_claims(record)
        return record

    async def close_rooms(self, record: EpochRecord, wait_s: float | None = None) -> None:
        """Close the rooms opened in this epoch and keep their outcomes. Idempotent; never raises."""
        if self.rooms is None:
            return
        try:
            record.rooms = await self.rooms.close_epoch(record.epoch_id, wait_s)
            record.rooms_refused = self.rooms.refusals(record.epoch_id)
        except Exception:  # noqa: BLE001 - rooms are advisory; the epoch record matters more
            log.exception("could not close the rooms of %s", record.epoch_id)

    def citation_verdicts(self, record: EpochRecord) -> CitationVerdicts | None:
        """The citation agent's epoch report (run before the ledger); the ledger applies its entailment
        verdicts by claim id. Without the agent, entailment stays ``not_run`` on every cited claim."""
        return record.citations

    def claim_ledger(self, record: EpochRecord, unmatched: list[str] | None) -> ClaimLedger:
        authors = {u.role: u.model for u in record.usage}
        context = [record.spec.phenomenon]
        if record.lab is not None:
            if card_author := record.lab.authors.get("card"):
                authors["solver"] = card_author
            if record.lab.agenda is not None:
                context.append(record.lab.agenda.question)
        return build_ledger(epoch_id=record.epoch_id, pack=record.pack, card=record.card, lean=record.lean,
                            model=record.model, path=record.path, authors=authors, unmatched=unmatched,
                            citations=self.citation_verdicts(record), context=context)

    async def record_claims(self, record: EpochRecord) -> None:
        """Claims-as-nodes memory: written by the runner alone, after the manifest and the gates."""
        if self.graph is None or record.outcome in (None, "error", "budget"):
            return
        try:
            await asyncio.to_thread(self.graph.record_epoch, record)
        except Exception:  # noqa: BLE001 - claim memory must never fail a finished epoch
            log.exception("could not record claims for %s", record.epoch_id)

    async def after_manifest(self, record: EpochRecord, failed: list[str] | None = None) -> None:
        """Lessons are written only after the manifest is persisted."""
        if self.memory is None or record.outcome in (None, "error", "budget"):
            return
        await self.memory.write_lesson(
            make_lesson(record.epoch_id, record.spec.corpus, record.outcome, failed or [], record.prompt_version)
        )

    async def research_callback(self, deps: AgentDeps, corpus: Corpus, question: str) -> EvidencePack:
        return await run_research(deps, corpus, question)

    async def _engineering_callback(
        self, deps: AgentDeps, corpus: Corpus, question: str, record: EpochRecord, handoffs: HandoffLog
    ) -> EvidencePack:
        await handoffs.record("engineering", "research", question, record.usage)
        pack = await self.research_callback(deps, corpus, question)
        await handoffs.record("research", "engineering", pack, record.usage)
        return pack

    async def _stages(
        self, deps: AgentDeps, spec: EpochSpec, record: EpochRecord, scratch: Scratch, handoffs: HandoffLog
    ) -> None:
        if spec.seed_epoch:
            raise ValueError("re-certifying a seed epoch needs the lab pipeline ([lab] enabled = true)")
        record.pack = await run_research(deps, spec.corpus, spec.phenomenon)
        await self._stage(scratch, "pack", record.pack)
        await handoffs.record("research", "solver", record.pack, record.usage)

        card = await run_solver(deps, record.pack)
        await self._stage(scratch, "card", card)
        if card.refused:
            await handoffs.record("solver", "engineering", card, record.usage)
            record.card = card
            record.path = await run_engineering(deps, card, record.pack, GateSummary())
            await handoffs.record("engineering", "review", record.path, record.usage)
            record.outcome = "refused"
            return
        await handoffs.record("solver", "formalizer", card, record.usage)

        card = await run_formalizer(deps, card)
        await handoffs.record("formalizer", "lean", card, record.usage)
        card, record.lean = await self.gates.lean(deps, card)
        record.card = card
        await self._stage(scratch, "card_locked", card)
        # The modeling agent never sees predictions, so the recorded handoff omits them too.
        await handoffs.record("lean", "modeling", card.model_copy(update={"predictions": {}}), record.usage)

        record.model = await self.gates.model(deps, card)
        await self._stage(scratch, "model_run", record.model)
        await handoffs.record("modeling", "engineering", record.model, record.usage)

        record.path = await run_engineering(
            deps, card, record.pack, GateSummary(lean=record.lean, model=record.model),
            research=lambda q: self._engineering_callback(deps, spec.corpus, q, record, handoffs),
        )
        await self._stage(scratch, "path", record.path)
        await handoffs.record("engineering", "review", record.path, record.usage)
        record.outcome = "matched" if (record.model.matched and not record.path.refused) else "blocked"
