"""The citation agent. Runs after every stage handoff, on every chat-room message batch, on the
finished epoch's artifacts, and as a sweep over past epochs and rooms.

Per artifact, deterministic checks first:
  * every claim-bearing statement cites at least one evidence id;
  * every cited id is well formed, has a row in Turbopuffer, and its source is in the raw-file manifest;
  * the row's DOI or arXiv id resolves (cached metadata, rate-limited lookups);
  * quoted text matches the stored chunk (pack quotes, and quotes written inside a claim);
  * nothing cites a source the author was never given (pack ids, a room's evidence, DOIs in text).
Then the undergrad tier judges support, with escalation (``judge``). The report is JSON, saved in
``state/citations.sqlite`` and beside the epoch record, with a BibTeX and CSL JSON bibliography.
A report passes only with no blocking issue; the epoch's report is the ``Citations`` runner gate.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel

from research.chat.models import Message, new_id
from research.checks import check_citations, fold
from research.citations import bibliography
from research.citations.db import CitationDB
from research.citations.extract import Draft, Extracted, extract, is_claim_bearing, quoted_spans, well_formed
from research.citations.identifiers import IdentifierResolver, find_identifiers, identifier_for
from research.citations.judge import Item, Passage, SupportJudge, Unjudged, claim_hash
from research.citations.manifest import source_key
from research.citations.models import (
    CHECKER_VERSION,
    CitationReport,
    ClaimCheck,
    Issue,
    SourceCheck,
    SupportVerdict,
)
from research.citations.settings import CitationSettings
from research.models import (
    Agenda,
    EpochDecision,
    EvidencePack,
    Hit,
    ItemRecord,
    MechanismCard,
    ProductPath,
    RefereeReport,
)
from research.models_client import ModelClient
from research.prompting import PromptLibrary
from research.scratch import sha256_json
from research.store import CORPUS_NAMESPACES, Store, locator_for

if TYPE_CHECKING:
    from research.chat.service import ConversationService
    from research.epoch import EpochRecord, LocalRecordSink

log = logging.getLogger("research.citations")
# not_in_manifest is retried too: the manifest catches up when a writer is backfilled.
METHOD_STEP = "card.step:"
RETRY_CODES = frozenset({"identifier_pending", "unjudged", "not_in_manifest"})


@dataclass
class _Source:
    check: SourceCheck
    issues: list[Issue] = field(default_factory=list)
    text: str = ""


@dataclass
class _Target:
    """Where judge calls are charged: an epoch's own key, or a room or sweep key with its own cap."""

    models: ModelClient | None
    ledger_key: str
    epoch_cap: float | None = None


def artifact_sha(obj: object, known: set[str] | None) -> str:
    body = obj.model_dump(mode="json") if isinstance(obj, BaseModel) else obj
    return sha256_json({"obj": body, "known": sorted(known) if known is not None else None})


def needs_retry(report: CitationReport) -> bool:
    return report.checker_version != CHECKER_VERSION or any(i.code in RETRY_CODES for i in report.all_issues())


def stale_citation_check(record: EpochRecord) -> bool:
    """The record's Citations check disagrees with its stored report (re-checked after the epoch ran)."""
    row = next((c for c in record.checks if c.name == "Citations"), None)
    if record.citations is None:
        return False
    fresh = check_citations(record.citations)
    return row is None or row.passed != fresh.passed or not row.detail.startswith(fresh.detail[:80])


def refresh_citation_check(record: EpochRecord) -> None:
    """A re-check replaces the epoch's Citations check, so History and the dashboard show the current gate
    (the epoch-time result stays in the stored report history, not in the check row)."""
    fresh = check_citations(record.citations)
    fresh = fresh.model_copy(update={"detail": f"{fresh.detail} (re-checked)"[:300]})
    record.checks = [fresh if c.name == "Citations" else c for c in record.checks]
    if not any(c.name == "Citations" for c in record.checks):
        record.checks.append(fresh)


class CitationAgent:
    def __init__(self, *, store: Store, db: CitationDB, resolver: IdentifierResolver, settings: CitationSettings,
                 prompts: PromptLibrary, records_dir: Path, epoch_models: ModelClient | None = None,
                 background_models: ModelClient | None = None) -> None:
        self.store = store
        self.db = db
        self.resolver = resolver
        self.settings = settings
        self.prompts = prompts
        self.records_dir = records_dir
        self.epoch_models = epoch_models
        self.background_models = background_models
        self._given: dict[str, dict[str, Hit]] = {}

    # ------------------------------------------------------------------ one artifact

    async def check(self, obj: object, *, artifact_key: str, target: _Target, epoch_id: str | None = None,
                    conversation_id: str | None = None, known: set[str] | None = None,
                    hits: dict[str, Hit] | None = None, author_model: str | None = None) -> CitationReport | None:
        ex = extract(obj, known=known, hits=hits)
        if ex is None:
            return None
        return await self.report(ex, artifact_key=artifact_key, sha=artifact_sha(obj, known), target=target,
                                 epoch_id=epoch_id, conversation_id=conversation_id, known=known,
                                 hits=hits or {}, author_model=author_model)

    async def report(self, ex: Extracted, *, artifact_key: str, sha: str, target: _Target, epoch_id: str | None,
                     conversation_id: str | None, known: set[str] | None, hits: dict[str, Hit],
                     author_model: str | None) -> CitationReport:
        cached = await self.db.cached_report(artifact_key, sha, CHECKER_VERSION)
        if cached is not None and not needs_retry(cached):
            return cached
        all_hits = {**hits, **ex.hits}
        report = CitationReport(report_id=new_id("cit"), artifact_kind=ex.kind, artifact_key=artifact_key,
                                artifact_sha256=sha, epoch_id=epoch_id, conversation_id=conversation_id)
        ids = list(dict.fromkeys([*ex.refs, *(i for d in ex.claims for i in d.citations)]))
        sources = {i: await self._source(i, ex, known, all_hits) for i in ids}
        report.sources = [s.check for s in sources.values()]
        report.issues = list(ex.issues)
        cited = {i for d in ex.claims for i in d.citations}
        for evidence_id in ex.refs:
            if evidence_id not in cited:
                report.issues += sources[evidence_id].issues
        allowed_ids = self._allowed_identifiers(all_hits, sources) if known is not None else None
        report.claims = [await self._claim(d, sources, allowed_ids) for d in ex.claims]
        await self._judge(report, ex, sources, target, author_model)
        report.passed = not report.blocking()
        await self.db.save_report(report)
        return report

    async def _source(self, evidence_id: str, ex: Extracted, known: set[str] | None,
                      hits: dict[str, Hit]) -> _Source:
        hit = hits.get(evidence_id)
        src = _Source(SourceCheck(evidence_id=evidence_id, source_key=source_key(evidence_id)))
        if not well_formed(evidence_id):
            src.issues.append(Issue(code="unknown_id", severity="block", evidence_id=evidence_id,
                                    detail="not an evidence id of the form {source key}#{n} or {source key}#a"))
            return src
        if known is not None and evidence_id not in known:
            src.issues.append(Issue(code="not_given", severity="block", evidence_id=evidence_id,
                                    detail="the author was never given this source"))
        record = await self._locate(evidence_id, hit.corpus if hit else ex.corpus)
        if record is None:
            src.issues.append(Issue(code="not_in_store", severity="block", evidence_id=evidence_id,
                                    detail="no row with this id in Turbopuffer"))
            return src
        attrs = record.attributes
        src.text = str(attrs.get("text") or "")
        key = str(attrs.get("key") or source_key(evidence_id))
        src.check = src.check.model_copy(update={
            "corpus": record.corpus, "source_key": key, "in_store": True,
            "in_manifest": await self.db.in_manifest(record.corpus, key),
            "title": str(attrs.get("title") or ""), "year": attrs.get("year") if isinstance(attrs.get("year"), int)
            else None, "authors": [str(a) for a in attrs.get("authors") or []],
            "url": str(attrs["url"]) if attrs.get("url") else None, "locator": locator_for(attrs),
        })
        if not src.check.in_manifest:
            src.issues.append(Issue(code="not_in_manifest", severity="block", evidence_id=evidence_id,
                                    detail=f"source {key!r} is not in the raw-file manifest"))
        identifier = identifier_for(attrs, hit.citation if hit else "")
        if identifier:
            status, meta = await self.resolver.resolve(identifier)
            update: dict[str, object] = {"identifier": identifier, "identifier_status": status}
            if status == "resolved":
                update |= {k: v for k, v in (("title", meta.get("title")), ("year", meta.get("year")),
                                             ("authors", meta.get("authors")), ("url", meta.get("url"))) if v}
            src.check = src.check.model_copy(update=update)
            if status == "not_found":
                src.issues.append(Issue(code="identifier_not_found", severity="block", evidence_id=evidence_id,
                                        detail=f"{identifier} does not resolve"))
            elif status == "pending":
                src.issues.append(Issue(code="identifier_pending", severity="warn", evidence_id=evidence_id,
                                        detail=f"{identifier} not checked yet; the sweep retries it"))
        quote = ex.quotes.get(evidence_id)
        if quote is not None and fold(quote) not in fold(src.text):
            src.issues.append(Issue(code="quote_mismatch", severity="block", evidence_id=evidence_id,
                                    detail="the quote is not in the stored chunk"))
        return src

    async def _locate(self, evidence_id: str, corpus: str | None) -> ItemRecord | None:
        corpora = [corpus] if corpus in CORPUS_NAMESPACES else list(CORPUS_NAMESPACES)
        for c in corpora:
            record = await self.store.get(c, evidence_id)  # type: ignore[arg-type]
            if record is not None:
                return record
        return None

    @staticmethod
    def _allowed_identifiers(hits: dict[str, Hit], sources: dict[str, _Source]) -> set[str]:
        out = {i for h in hits.values() for i in find_identifiers(h.citation)}
        return out | {s.check.identifier for s in sources.values() if s.check.identifier}

    async def _claim(self, d: Draft, sources: dict[str, _Source], allowed_ids: set[str] | None) -> ClaimCheck:
        claim = ClaimCheck(claim_id=d.claim_id, text=d.text[:4000], citations=d.citations, relation=d.relation,
                           inherited=d.inherited)
        if not d.citations:
            claim.issues.append(Issue(code="uncited", severity="block", detail="claim-bearing statement with no "
                                                                                "citation"))
        for evidence_id in d.citations:
            claim.issues += sources[evidence_id].issues
        texts = [fold(sources[i].text) for i in d.citations if sources[i].text]
        for quote in quoted_spans(d.text, self.settings.quote_min_chars):
            if not any(fold(quote) in t for t in texts):
                claim.issues.append(Issue(code="quote_mismatch", severity="block",
                                          detail=f"quoted text not in any cited chunk: {quote[:120]}"))
        for identifier in find_identifiers(d.text):
            if allowed_ids is not None:
                if identifier not in allowed_ids:
                    claim.issues.append(Issue(code="not_given", severity="block",
                                              detail=f"{identifier} is not a source the author was given"))
                continue
            status, _ = await self.resolver.resolve(identifier)
            if status == "not_found":
                claim.issues.append(Issue(code="identifier_not_found", severity="block",
                                          detail=f"{identifier} does not resolve"))
        return claim

    async def _judge(self, report: CitationReport, ex: Extracted, sources: dict[str, _Source], target: _Target,
                     author_model: str | None) -> None:
        if not self.settings.judge or target.models is None:
            return
        judge = SupportJudge(target.models, self.prompts, self.db, batch_size=self.settings.batch_size)
        if not judge.available:
            return
        report.judge = "on"
        items: dict[str, Item] = {}
        by_claim: dict[str, str] = {}
        eligible = [c for c in report.claims if c.citations and not c.blocked]
        for claim in eligible[: self.settings.max_items_per_artifact]:
            passages = [Passage(id=i, title=sources[i].check.title, locator=sources[i].check.locator,
                                text=sources[i].text[: self.settings.passage_chars])
                        for i in claim.citations if sources[i].text]
            if not passages:
                continue
            key = claim_hash(claim.text, passages)
            items[key] = Item(key=key, claim=claim.text, context=ex.context, passages=passages)
            by_claim[claim.claim_id] = key
        verdicts: dict[str, SupportVerdict] = {}
        error = ""
        try:
            verdicts = await judge.judge(list(items.values()), ledger_key=target.ledger_key,
                                         epoch_cap=target.epoch_cap, author_model=author_model)
        except Unjudged as exc:
            error = str(exc)
        report.cost_usd = round(judge.cost_usd, 6)
        unjudged = "block" if self.settings.unjudged_blocks else "warn"
        for claim in eligible:
            key = by_claim.get(claim.claim_id)
            verdict = verdicts.get(key) if key else None
            if verdict is None:
                claim.issues.append(Issue(code="unjudged", severity=unjudged,
                                          detail=error or "support not judged (item limit or unsettled dispute)"))
                continue
            claim.support = verdict
            if verdict.label == "contradicts":
                claim.issues.append(Issue(code="contradicted", severity="block", detail=verdict.reason))
            elif verdict.label == "irrelevant":
                # A method step that cites nothing itself was judged against the card's whole source list; a
                # procedure ("simulate ...", "minimise ...") is checked by the notebook and Lean, not by sources.
                # Only a step with no factual content: no number, reporting verb or identifier (is_claim_bearing).
                method = claim.inherited and claim.claim_id.startswith(METHOD_STEP) and not is_claim_bearing(claim.text)
                claim.issues.append(Issue(code="unsupported", severity="warn" if method else "block",
                                          detail=("method step without its own citation: " if method else "")
                                          + verdict.reason))
            elif verdict.label == "partial":
                claim.issues.append(Issue(code="partial", severity="warn", detail=verdict.reason))

    # ------------------------------------------------------------------ epochs

    def _epoch_target(self, epoch_id: str) -> _Target:
        return _Target(self.epoch_models, epoch_id)

    def _author(self, role: str) -> str | None:
        models = self.epoch_models or self.background_models
        route = models.routing.agents.get(role) if models else None
        return route.model if route else None

    async def on_handoff(self, epoch_id: str, sender: str, recipient: str, obj: object) -> None:
        """Called by the handoff log after each stage handoff. Never raises."""
        try:
            given = self._given.setdefault(epoch_id, {})
            if isinstance(obj, EvidencePack):
                given.update({h.id: h for h in obj.all_hits()})
            kind, author = _kind_of(obj, recipient, self)
            if kind is None:
                return
            known = set(given) if given and not isinstance(obj, EvidencePack) else None
            await self.check(obj, artifact_key=f"{epoch_id}:{kind}", target=self._epoch_target(epoch_id),
                             epoch_id=epoch_id, known=known, hits=dict(given), author_model=author)
        except Exception:  # noqa: BLE001 - a citation failure must not change the epoch; the gate reruns it
            log.warning("citation check after %s -> %s in %s failed", sender, recipient, epoch_id, exc_info=True)

    async def check_epoch(self, record: EpochRecord, *, target: _Target | None = None) -> CitationReport:
        """The epoch's artifacts: pack, card, product path, the latest referee reports, agenda, decision."""
        epoch_id = record.epoch_id
        target = target or self._epoch_target(epoch_id)
        given = dict(self._given.pop(epoch_id, {}))
        if record.pack is not None:
            given.update({h.id: h for h in record.pack.all_hits()})
        known = set(given) if given else None
        authors = dict(record.lab.authors) if record.lab else {}
        parts: list[tuple[str, object, str | None]] = []
        if record.pack is not None:
            parts.append(("pack", record.pack, self._author("research")))
        if record.card is not None:
            parts.append(("card", record.card, authors.get("card") or self._author("solver")))
        if record.path is not None:
            parts.append(("path", record.path, authors.get("work") or self._author("engineering")))
        if record.lab is not None:
            latest: dict[str, RefereeReport] = {}
            for r in record.lab.referees:
                if r.artifact not in latest or r.round >= latest[r.artifact].round:
                    latest[r.artifact] = r
            parts += [(f"referee:{a}", r, None) for a, r in sorted(latest.items())]
            if record.lab.agenda is not None:
                parts.append(("agenda", record.lab.agenda, None))
            if record.lab.decision is not None:
                parts.append(("decision", record.lab.decision, None))
        epoch = CitationReport(report_id=new_id("cit"), artifact_kind="epoch", artifact_key=f"{epoch_id}:epoch",
                               artifact_sha256="", epoch_id=epoch_id)
        self.resolver.new_run()
        try:
            for name, obj, author in parts:
                rep = await self.check(obj, artifact_key=f"{epoch_id}:{name}", target=target, epoch_id=epoch_id,
                                       known=None if isinstance(obj, EvidencePack) else known, hits=given,
                                       author_model=author)
                if rep is None:
                    continue
                epoch.parts.append(rep.report_id)
                # Claim ids are unique across artifacts and match the claim ledger's (card.step:2, ...).
                epoch.claims += rep.claims
                epoch.issues += rep.issues
                epoch.cost_usd = round(epoch.cost_usd + rep.cost_usd, 6)
                epoch.judge = "on" if rep.judge == "on" else epoch.judge
                for s in rep.sources:
                    if s.evidence_id not in {x.evidence_id for x in epoch.sources}:
                        epoch.sources.append(s)
        except Exception as exc:  # noqa: BLE001 - an unexpected failure is a failed check, not a crash
            log.warning("citation check of epoch %s failed", epoch_id, exc_info=True)
            epoch.issues.append(Issue(code="unjudged", severity="block", detail=f"check failed: {exc}"[:1000]))
        epoch.artifact_sha256 = sha256_json(epoch.parts)
        epoch.passed = not epoch.blocking()
        await self.db.save_report(epoch)
        self.write_files(epoch)
        return epoch

    def write_files(self, report: CitationReport) -> None:
        if report.epoch_id is None:
            return
        self.records_dir.mkdir(parents=True, exist_ok=True)
        base = self.records_dir / report.epoch_id
        base.with_name(f"{report.epoch_id}.citations.json").write_text(report.model_dump_json(indent=1))
        base.with_name(f"{report.epoch_id}.bib").write_text(bibliography.bibtex(report.sources))
        base.with_name(f"{report.epoch_id}.csl.json").write_text(
            json.dumps(bibliography.csl_json(report.sources), indent=1, ensure_ascii=False))

    def stored_report(self, epoch_id: str) -> CitationReport | None:
        path = self.records_dir / f"{epoch_id}.citations.json"
        return CitationReport.model_validate_json(path.read_text()) if path.exists() else None

    # ------------------------------------------------------------------ chat rooms

    async def check_messages(self, conversation_id: str, messages: list[Message], *, allowed: set[str] | None,
                             hits: dict[str, Hit] | None = None, target: _Target | None = None,
                             epoch_id: str | None = None) -> CitationReport | None:
        """One report per batch of room messages. ``allowed`` is the room's evidence (None: unknown)."""
        batch = [m for m in messages if m.kind == "message"]
        if not batch:
            return None
        target = target or _Target(self.background_models, f"citations-room-{conversation_id}",
                                   self.settings.room_usd)
        ex = Extracted(kind="chat", context=f"Group discussion {conversation_id}")
        for m in batch:
            part = extract(m, known=allowed, hits=hits)
            if part is not None:
                ex.claims += part.claims
        try:
            return await self.report(ex, artifact_key=f"room:{conversation_id}:{batch[0].id}",
                                     sha=artifact_sha([m.model_dump(mode="json") for m in batch], allowed),
                                     target=target, epoch_id=epoch_id, conversation_id=conversation_id,
                                     known=allowed, hits=hits or {}, author_model=None)
        except Exception:  # noqa: BLE001 - a room keeps running if its citation check fails
            log.warning("citation check of room %s failed", conversation_id, exc_info=True)
            return None

    # ------------------------------------------------------------------ sweep

    def sweep_target(self) -> _Target:
        day = datetime.now(UTC).date().isoformat()
        return _Target(self.background_models, f"citations-sweep-{day}", self.settings.sweep_usd_per_day)

    async def sweep(self, sink: LocalRecordSink, conversations: ConversationService | None = None) -> dict[str, int]:
        """Check finished epochs with no current report (or a pending identifier or unjudged claim),
        then room messages not checked yet. Bounded by ``sweep_max_artifacts`` and the sweep's cap."""
        target = self.sweep_target()
        self.resolver.new_run()
        epochs = rooms = 0
        for record in await sink.list_records(limit=200):
            if epochs >= self.settings.sweep_max_artifacts:
                break
            if record.finished_at is None or record.outcome is None:
                continue
            existing = record.citations or self.stored_report(record.epoch_id)
            if existing is not None and not needs_retry(existing):
                if record.citations is not None and stale_citation_check(record):
                    refresh_citation_check(record)
                    await sink.update_record(record)
                continue
            record.citations = await self.check_epoch(record, target=target)
            refresh_citation_check(record)
            await sink.update_record(record)
            epochs += 1
        if conversations is not None:
            for summary in await conversations.summaries(kind="room", limit=100):
                if rooms >= self.settings.sweep_max_artifacts:
                    break
                rooms += await self._sweep_room(conversations, summary.conversation.id, target)
        return {"epochs": epochs, "room_batches": rooms}

    async def _sweep_room(self, conversations: ConversationService, conversation_id: str, target: _Target) -> int:
        thread = await conversations.thread(conversation_id)
        if thread is None:
            return 0
        cursor_name = f"room:{conversation_id}"
        done = int(await self.db.get_cursor(cursor_name) or 0)
        new = [m for m in thread.messages if m.seq > done]
        if not new:
            return 0
        policy = thread.conversation.policy or {}
        allowed = set(policy.get("evidence_ids") or []) or None
        batches = 0
        size = self.settings.room_batch_messages
        for i in range(0, len(new), size):
            await self.check_messages(conversation_id, new[i:i + size], allowed=allowed, target=target,
                                      epoch_id=thread.conversation.epoch_id)
            batches += 1
        await self.db.set_cursor(cursor_name, str(max(m.seq for m in new)))
        return batches


def _kind_of(obj: object, recipient: str, agent: CitationAgent) -> tuple[str | None, str | None]:
    """Artifact key suffix and author model for a handed-off object; None for objects without citations."""
    match obj:
        case EvidencePack():
            return ("pack" if recipient == "solver" else f"pack:{recipient}"), agent._author("research")
        case MechanismCard():
            return "card", agent._author("solver")
        case ProductPath():
            return "path", agent._author("engineering")
        case RefereeReport():
            return f"referee:{obj.artifact}:{obj.round}", None
        case Agenda():
            return "agenda", None
        case EpochDecision():
            return "decision", None
        case _:
            return None, None
