"""The citation agent: deterministic checks, the support judge and its escalation, reports,
bibliographies, the gate, and each trigger (handoff, room batch, epoch, sweep). No network."""

import json
from datetime import UTC, datetime

import pytest

import agentfakes
from agentfakes import caps, seeded_store
from chatfakes import service as chat_service
from fakes import FakeEmbedder, FakeTurbopuffer, unit
from labfakes import lab_prices, lab_routing
from research.chat.handoffs import HandoffLog
from research.chat.models import Message
from research.chat.room import Participant, RoomRunner, RoomSpec
from research.checks import check_citations
from research.citations import bibliography, manifest
from research.citations.agent import CitationAgent, _Target, needs_retry
from research.citations.db import CitationDB
from research.citations.extract import extract, is_claim_bearing, well_formed
from research.citations.identifiers import IdentifierResolver, find_identifiers
from research.citations.models import CHECKER_VERSION, CitationReport, Issue, SourceCheck
from research.citations.settings import CitationSettings, ResolveSettings
from research.epoch import EpochRecord, EpochRunner, EpochSpec, LocalRecordSink, build_manifest
from research.lab.independence import Review, faculty_verdict
from research.models import AddItemsRequest, EvidencePack, Hit, ItemRow, MechanismCard, ProductPath
from research.models_client import ModelClient, ProviderReply
from research.promptgate import check as promptgate_check
from research.prompting import AGENTS, PromptLibrary
from research.selfdev.guard import protected_kind
from research.spend import SpendLedger
from research.store import Store
from test_lab_pipeline import CASIMIR, MatchGates, lab_script

ROUTES = {"agents": {
    "citation_check": {"tier": "undergrad", "max_tokens": 1000, "expected_output_tokens": 300},
    "citation_referee_card": {"tier": "validator_card", "max_tokens": 1000, "expected_output_tokens": 300},
    "citation_referee_work": {"tier": "validator_work", "max_tokens": 1000, "expected_output_tokens": 300},
}}
FORD0 = "Quantum inequalities bound the magnitude and duration of negative energy."
FORD1 = "The Casimir effect gives a static negative energy density between plates."
CROSSREF_OK = json.dumps({"message": {"title": ["Restrictions on negative energy density"],
                                      "author": [{"given": "L. H.", "family": "Ford"},
                                                 {"given": "Thomas A.", "family": "Roman"}],
                                      "issued": {"date-parts": [[1995, 4]]}, "container-title": ["Phys. Rev. D"],
                                      "URL": "https://doi.org/10.1103/physrevd.51.4277"}})
ARXIV_OK = """<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/2001.01234v2</id><title>Averaged null energy
 in curved space</title><published>2020-01-04T00:00:00Z</published>
<author><name>Ada Kontou</name></author></entry></feed>"""


def items_of(user: str) -> list[dict]:
    return json.loads(user.split("Items:\n", 1)[1].split("\n\nReturn one verdict")[0])


class JudgeProvider:
    """Answers citation-checker prompts with ``labels[model](claim)``."""

    name = "fake"

    def __init__(self, labels: dict | None = None) -> None:
        self.labels = labels or {}
        self.calls: list[tuple[str, list[dict], str]] = []

    async def complete(self, *, model, system, user, max_tokens):
        assert "You are the citation checker" in system
        items = items_of(user)
        self.calls.append((model, items, user))
        label = self.labels.get(model, lambda claim: "supports")
        verdicts = [{"item": it["item"], "label": label(it["claim"]),
                     "reason": f"{model} read {it['passages'][0]['id']}"} for it in items]
        return ProviderReply(text=json.dumps({"verdicts": verdicts}), input_tokens=100, output_tokens=50)


async def make(tmp_path, labels=None, *, fetcher=None, provider=None, **cfg):
    tp = FakeTurbopuffer()
    store = Store(tp, FakeEmbedder(default=1))
    db = await CitationDB(tmp_path / "citations.sqlite").open()
    store.add_upsert_listener(manifest.upsert_recorder(db))
    await store.upsert(AddItemsRequest(corpus="negative-energy", source_key="ford1995", rows=[
        ItemRow(id="ford1995#0", modality="chunk", vector=unit(1), title="Ford and Roman 1995", text=FORD0, page=1,
                doi="10.1103/PhysRevD.51.4277", authors=["L. H. Ford", "T. A. Roman"], year=1995),
        ItemRow(id="ford1995#1", modality="chunk", vector=unit(2), title="Ford and Roman 1995", text=FORD1, page=4),
    ]))
    await store.upsert(AddItemsRequest(corpus="negative-energy", source_key="kontou2020", rows=[
        ItemRow(id="kontou2020#0", modality="abstract", vector=unit(3), title="Averaged null energy",
                text="The averaged null energy condition holds on achronal geodesics.", arxiv_id="2001.01234v2"),
    ]))
    provider = provider or JudgeProvider(labels)
    ledger = await SpendLedger(lab_prices(), caps(), tmp_path / "spend.sqlite").open()
    models = ModelClient(ledger, lab_routing(**ROUTES), {"fake": provider})
    resolver = IdentifierResolver(db, ResolveSettings(online=fetcher is not None), fetcher)
    agent = CitationAgent(store=store, db=db, resolver=resolver, settings=CitationSettings(**cfg),
                          prompts=PromptLibrary(), records_dir=tmp_path / "records", epoch_models=models,
                          background_models=models)
    return agent, provider, tp, db


def hit(i, text, title="Ford and Roman 1995", citation="doi:10.1103/PhysRevD.51.4277"):
    return Hit(id=i, corpus="negative-energy", modality="chunk", score=1.0, title=title, citation=citation,
               locator="p. 1", quote=text)


def pack(*hits):
    return EvidencePack(corpus="negative-energy", phenomenon=CASIMIR, support=list(hits), contradict=[], context=[],
                        gaps=[])


def card(**kw):
    base = dict(corpus="negative-energy", phenomenon=CASIMIR, refused=False,
                statement="Static negative energy density appears between plates.", steps=[], constraints=[],
                supported_by=["ford1995#1"], ruled_out_by=[], falsifier="measure", math_claims=[], inputs=[],
                predictions={}, prediction_units={}, confidence="low")
    return MechanismCard(**{**base, **kw})


def codes(claim_or_report):
    issues = claim_or_report.issues if hasattr(claim_or_report, "claim_id") else claim_or_report.all_issues()
    return sorted({i.code for i in issues})


def epoch_target(agent, key="e1", cap=None):
    return _Target(agent.epoch_models, key, cap)


# --------------------------------------------------------------------------- parsing


def test_identifiers_and_claim_bearing_statements():
    assert find_identifiers("see doi:10.1103/PhysRevD.51.4277. and arXiv:2001.01234v2") == [
        "doi:10.1103/physrevd.51.4277", "arxiv:2001.01234"]
    assert find_identifiers("https://arxiv.org/abs/gr-qc/9410043") == ["arxiv:gr-qc/9410043"]
    assert is_claim_bearing("Ford and Roman showed the bound scales as tau^-4.")
    assert is_claim_bearing("The gap is 1 um.")
    assert not is_claim_bearing("Which plate spacing should we use?")
    assert not is_claim_bearing("(pass)")


def test_citation_prompt_and_code_are_protected():
    assert "citation" in AGENTS and PromptLibrary().template("citation").startswith("You are the citation checker")
    assert protected_kind("prompts/citation.md") == "protected_core"
    assert protected_kind("src/research/citations/agent.py") == "protected_core"
    assert protected_kind("config/citations.toml") == "protected_core"
    ok, reasons = promptgate_check(["prompts/citation.md", "prompts/VERSION"], 3, 4)
    assert not ok and "not allowlisted: prompts/citation.md" in reasons
    assert promptgate_check(["prompts/solver.md", "prompts/VERSION"], 3, 4)[0]


# --------------------------------------------------------------------------- manifest


async def test_manifest_records_upserts_and_backfills_rows_written_around_the_store(tmp_path):
    agent, _, tp, db = await make(tmp_path)
    assert await db.in_manifest("negative-energy", "ford1995")
    tp.namespace("negative-energy").rows["rogue#0"] = {"id": "rogue#0", "key": "rogue", "text": FORD1,
                                                      "vector": unit(4), "modality": "chunk"}
    assert not await db.in_manifest("negative-energy", "rogue")
    assert await manifest.backfill(agent.store, db, ["negative-energy"]) == 3
    assert await db.in_manifest("negative-energy", "rogue")
    assert await db.get_cursor(manifest.BACKFILL_CURSOR) == "3"


async def test_a_backfill_done_under_the_old_cursor_runs_again_for_abstract_rows(tmp_path):
    """G-2 epoch 49b43e: openalex:W3042769721#a (a "wanted" paper's abstract row) was in the store but not in
    the manifest, because the crawl wrote it before its writer recorded upserts and the backfill had run."""
    agent, _, tp, db = await make(tmp_path)
    await db.set_cursor("manifest_backfilled", "61275")  # the v1 backfill, done before that row was written
    tp.namespace("negative-energy").rows["openalex:W3042769721#a"] = {
        "id": "openalex:W3042769721#a", "key": "openalex:W3042769721", "text": FORD1, "vector": unit(4),
        "modality": "abstract"}
    assert await db.get_cursor(manifest.BACKFILL_CURSOR) is None  # so startup and the sweep backfill again
    await manifest.backfill(agent.store, db, ["negative-energy"])
    assert await db.in_manifest("negative-energy", "openalex:W3042769721")


# --------------------------------------------------------------------------- deterministic checks


async def test_pack_checks_store_manifest_and_quotes(tmp_path):
    agent, provider, tp, _ = await make(tmp_path)
    tp.namespace("negative-energy").rows["rogue#0"] = {"id": "rogue#0", "key": "rogue", "text": FORD1,
                                                      "vector": unit(4), "modality": "chunk"}
    p = pack(hit("ford1995#0", FORD0[:40]), hit("ford1995#1", "a quote the paper never had"),
             hit("ghost#0", "anything"), hit("rogue#0", FORD1[:30], title="Rogue"), hit("nohash", "x"))
    report = await agent.check(p, artifact_key="e1:pack", target=epoch_target(agent), epoch_id="e1")
    by_id = {}
    for issue in report.issues:
        by_id.setdefault(issue.evidence_id, set()).add(issue.code)
    assert by_id == {"ford1995#1": {"quote_mismatch", "identifier_pending"}, "ghost#0": {"not_in_store"},
                     "rogue#0": {"not_in_manifest", "identifier_pending"}, "nohash": {"unknown_id"},
                     "ford1995#0": {"identifier_pending"}}
    assert not report.passed and provider.calls == []  # a pack makes no claims to judge


async def test_card_claims_inline_inherited_uncited_quotes_and_given_sources(tmp_path):
    agent, provider, _, _ = await make(tmp_path)
    p = pack(hit("ford1995#0", FORD0), hit("ford1995#1", FORD1))
    c = card(steps=["Quantum inequalities limit the pulse [ford1995#0].", "vacuum modes between plates"],
             constraints=['The paper says "negative energy lasts forever between plates".',
                          "See doi:10.5555/never-given for the scaling."])
    report = await agent.check(c, artifact_key="e1:card", target=epoch_target(agent), epoch_id="e1",
                               known=p.hit_ids(), hits={h.id: h for h in p.all_hits()},
                               author_model="anth-opus")
    claims = {x.claim_id: x for x in report.claims}
    assert claims["card.step:0"].citations == ["ford1995#0"] and not claims["card.step:0"].inherited
    assert claims["card.step:1"].citations == ["ford1995#1"] and claims["card.step:1"].inherited
    assert "quote_mismatch" in codes(claims["card.constraint:0"])
    assert "not_given" in codes(claims["card.constraint:1"])
    assert claims["card.step:0"].support.label == "supports" and claims["card.step:0"].support.model == "deepseek"
    assert not report.passed and report.judge == "on"

    uncited = await agent.check(card(supported_by=[]), artifact_key="e2:card", target=epoch_target(agent, "e2"),
                                known=p.hit_ids())
    assert codes(uncited.claims[0]) == ["uncited"] and not uncited.passed

    outside = await agent.check(card(supported_by=["kontou2020#0"]), artifact_key="e3:card",
                                target=epoch_target(agent, "e3"), known=p.hit_ids())
    assert "not_given" in codes(outside.claims[0])

    refused = MechanismCard(corpus="negative-energy", phenomenon=CASIMIR, refused=True, statement="nothing supports",
                            steps=[], constraints=[], supported_by=[], ruled_out_by=["ford1995#0"], falsifier="",
                            math_claims=[], inputs=[], predictions={}, prediction_units={}, confidence="none")
    r = await agent.check(refused, artifact_key="e4:card", target=epoch_target(agent, "e4"), known=p.hit_ids())
    assert r.claims == [] and r.sources[0].in_manifest


async def test_product_path_must_name_sources_from_the_pack(tmp_path):
    agent, _, _, _ = await make(tmp_path)
    p = pack(hit("ford1995#1", FORD1))
    path = ProductPath(refused=False, artifact="rig", already_exists=["AFM Casimir setups", "Ford and Roman 1995"],
                       next_experiment="", claims_refused=[], who_it_is_for="", risks=[])
    report = await agent.check(path, artifact_key="e1:path", target=epoch_target(agent), known=p.hit_ids(),
                               hits={h.id: h for h in p.all_hits()}, author_model="kimi")
    assert [i.code for i in report.issues] == ["not_given"] and "AFM Casimir" in report.issues[0].detail
    assert report.claims[0].citations == ["ford1995#1"] and not report.passed


# --------------------------------------------------------------------------- the judge


async def test_disagreement_escalates_to_a_validator_of_another_family_and_its_label_is_final(tmp_path):
    def undergrad(claim):
        return "irrelevant" if "pulse" in claim or "forever" in claim else "supports"

    def kimi(claim):
        return "supports" if "pulse" in claim else "contradicts"

    agent, provider, _, _ = await make(tmp_path, {"deepseek": undergrad, "kimi": kimi})
    p = pack(hit("ford1995#0", FORD0), hit("ford1995#1", FORD1))
    c = card(steps=["The pulse is bounded [ford1995#0].", "Negative energy lasts forever [ford1995#0]."])
    report = await agent.check(c, artifact_key="e1:card", target=epoch_target(agent), known=p.hit_ids(),
                               author_model="anth-opus")
    claims = {x.claim_id: x for x in report.claims}
    assert claims["card.step:0"].support.label == "supports"
    step0 = claims["card.step:0"].support
    assert step0.escalated_from == "irrelevant" and step0.model == "kimi" and step0.first_model == "deepseek"
    assert codes(claims["card.step:1"]) == ["contradicted", "identifier_pending"] and not report.passed
    assert [m for m, _, _ in provider.calls] == ["deepseek", "kimi"]
    assert "first reader disagreed" in provider.calls[1][2]
    assert len(provider.calls[1][1]) == 2  # only the disputed items go to the validator

    # Kimi-authored work goes to the other validator (Sonnet), never to its own family.
    agent2, provider2, _, _ = await make(tmp_path / "b", {"deepseek": lambda claim: "irrelevant"})
    path = ProductPath(refused=False, artifact="rig", already_exists=["Ford and Roman 1995"], next_experiment="",
                       claims_refused=[], who_it_is_for="", risks=[])
    await agent2.check(path, artifact_key="e1:path", target=epoch_target(agent2), known=p.hit_ids(),
                       hits={h.id: h for h in p.all_hits()}, author_model="kimi")
    assert [m for m, _, _ in provider2.calls] == ["deepseek", "anth-sonnet"]


async def test_an_uncited_method_step_only_warns_but_uncited_facts_still_block(tmp_path):
    """G-2 epoch 49b43e: method steps ("Simulate gb.state_space ...", "Minimise X = sum b_n ...") cited nothing,
    inherited the card's data cards, were judged irrelevant to them, and blocked the epoch."""
    method = "Simulate the state space with the trapezoid profile and read the steady-state peak"
    numeric = "Simulate with a round-trip efficiency of 0.86 and read the peak"
    fact = "The bound is valid only for small deviations of the machine angles"

    def unrelated(claim):
        return "irrelevant" if ("Simulate" in claim or "valid only" in claim) else "supports"

    agent, _, _, _ = await make(tmp_path, {"deepseek": unrelated, "kimi": unrelated})
    p = pack(hit("ford1995#0", FORD0), hit("ford1995#1", FORD1))
    report = await agent.check(card(steps=[method, numeric], constraints=[fact]), artifact_key="e1:card",
                               target=epoch_target(agent), epoch_id="e1", known=p.hit_ids(),
                               hits={h.id: h for h in p.all_hits()}, author_model="anth-opus")
    claims = {x.claim_id: x for x in report.claims}
    step = [i for i in claims["card.step:0"].issues if i.code == "unsupported"]
    assert claims["card.step:0"].inherited and [i.severity for i in step] == ["warn"]
    assert step[0].detail.startswith("method step without its own citation")
    assert [i.severity for i in claims["card.constraint:0"].issues if i.code == "unsupported"] == ["block"]
    # a step that states a number (a factual input) still needs its own citation
    assert [i.severity for i in claims["card.step:1"].issues if i.code == "unsupported"] == ["block"]


async def test_judgments_are_cached_by_claim_and_partial_only_warns(tmp_path):
    agent, provider, _, _ = await make(tmp_path, {"deepseek": lambda claim: "partial"})
    p = pack(hit("ford1995#1", FORD1))
    first = await agent.check(card(), artifact_key="e1:card", target=epoch_target(agent), known=p.hit_ids())
    assert codes(first.claims[0]) == ["partial"] and first.passed
    again = await agent.check(card(falsifier="changed"), artifact_key="e1:card", target=epoch_target(agent),
                              known=p.hit_ids())
    assert again.report_id != first.report_id and len(provider.calls) == 1


async def test_a_judge_that_cannot_run_leaves_claims_unjudged_and_blocking(tmp_path):
    agent, provider, _, _ = await make(tmp_path)
    p = pack(hit("ford1995#1", FORD1))
    report = await agent.check(card(), artifact_key="e1:card", target=epoch_target(agent, cap=1e-9),
                               known=p.hit_ids())
    assert codes(report.claims[0]) == ["unjudged"] and "budget" in report.claims[0].issues[0].detail
    assert not report.passed and provider.calls == []
    lenient, _, _, _ = await make(tmp_path / "b", unjudged_blocks=False)
    r = await lenient.check(card(), artifact_key="e1:card", target=epoch_target(lenient, cap=1e-9), known=p.hit_ids())
    assert r.passed


# --------------------------------------------------------------------------- identifiers


async def test_identifiers_resolve_from_cache_with_rate_limits_and_pending_retries(tmp_path):
    urls: list[str] = []

    async def fetch(url):
        urls.append(url)
        if "crossref" in url and "physrevd" in url.lower():
            return 200, CROSSREF_OK
        if "arxiv" in url:
            return 200, ARXIV_OK
        return 404, ""

    agent, _, _, db = await make(tmp_path, fetcher=fetch)
    now = [0.0]
    waits: list[float] = []

    async def sleep(s):
        waits.append(s)
        now[0] += s

    agent.resolver._clock, agent.resolver._sleep = (lambda: now[0]), sleep
    status, meta = await agent.resolver.resolve("doi:10.1103/physrevd.51.4277")
    assert status == "resolved" and meta["year"] == 1995 and meta["authors"][0] == "L. H. Ford"
    assert (await agent.resolver.resolve("doi:10.9999/missing"))[0] == "not_found"
    assert await agent.resolver.resolve("doi:10.1103/physrevd.51.4277") == ("resolved", meta)  # cached
    assert (await agent.resolver.resolve("arxiv:2001.01234"))[1]["title"] == "Averaged null energy in curved space"
    assert (await agent.resolver.resolve("arxiv:2002.00001"))[0] == "resolved"
    assert waits == [1.0, 3.0]  # Crossref 1 s apart; arXiv 3 s apart
    assert len(urls) == 4 and (await db.get_metadata("doi:10.9999/missing", 7))[0] == "not_found"

    async def offline(url):
        raise OSError("no route")

    agent.resolver.fetcher = offline
    assert (await agent.resolver.resolve("doi:10.1/new"))[0] == "pending"
    assert await db.get_metadata("doi:10.1/new", 7) is None  # pending is not cached
    agent.resolver.lookups = agent.resolver.settings.max_lookups_per_run
    agent.resolver.fetcher = fetch
    assert (await agent.resolver.resolve("doi:10.1/other"))[0] == "pending"


async def test_a_cited_doi_that_does_not_resolve_blocks(tmp_path):
    async def fetch(url):
        return 404, ""

    agent, _, _, _ = await make(tmp_path, fetcher=fetch)
    report = await agent.check(pack(hit("ford1995#0", FORD0)), artifact_key="e1:pack", target=epoch_target(agent))
    assert codes(report) == ["identifier_not_found"] and not report.passed


# --------------------------------------------------------------------------- epochs and the gate


async def test_epoch_report_bibliography_files_and_gate(tmp_path):
    async def fetch(url):
        return (200, CROSSREF_OK) if "crossref" in url else (200, ARXIV_OK)

    agent, _, _, _ = await make(tmp_path, fetcher=fetch)
    p = pack(hit("ford1995#0", FORD0), hit("ford1995#1", FORD1),
             hit("kontou2020#0", "averaged null energy condition", title="Averaged null energy",
                 citation="arxiv:2001.01234"))
    record = EpochRecord(epoch_id="e-bib", spec=EpochSpec(corpus="negative-energy", phenomenon=CASIMIR),
                         prompt_version=1, git_rev="x", started_at=datetime.now(UTC), pack=p, card=card())
    report = await agent.check_epoch(record)
    assert report.passed and report.artifact_kind == "epoch" and len(report.parts) == 2
    assert [c.claim_id for c in report.claims] == ["card.statement"]
    files = sorted(x.name for x in (tmp_path / "records").iterdir())
    assert files == ["e-bib.bib", "e-bib.citations.json", "e-bib.csl.json"]
    bib = (tmp_path / "records" / "e-bib.bib").read_text()
    assert "@article{ford1995," in bib and "doi = {10.1103/physrevd.51.4277}" in bib
    assert "author = {L. H. Ford and Thomas A. Roman}" in bib and "eprint = {2001.01234}" in bib
    csl = json.loads((tmp_path / "records" / "e-bib.csl.json").read_text())
    assert csl[0]["DOI"] == "10.1103/physrevd.51.4277" and csl[0]["author"][1] == {"family": "Roman",
                                                                                   "given": "Thomas A."}
    assert agent.stored_report("e-bib") == report
    assert check_citations(report).passed and not check_citations(None).passed
    assert (await agent.db.report(report.report_id)).passed


def test_bibtex_escapes_special_characters():
    out = bibliography.bibtex([SourceCheck(evidence_id="k#0", source_key="k", in_store=True,
                                           title="Energy & {heat} 50% #1")])
    assert "title = {Energy \\& \\{heat\\} 50\\% \\#1}" in out and out.startswith("@misc{k,")


async def test_failed_citations_block_a_matched_lab_epoch_and_the_faculty_count(tmp_path, monkeypatch):
    """The lab fixture's product path names 'AFM Casimir setups', which is not in the pack."""
    monkeypatch.setitem(agentfakes.ROLE_MARKERS, "citation", "You are the citation checker")
    script = lab_script()

    def respond(role, system, user):
        if role == "citation":
            return {"verdicts": [{"item": it["item"], "label": "supports", "reason": "ok"} for it in items_of(user)]}
        return script(role, system, user)

    store, _ = await seeded_store()
    provider = agentfakes.ScriptedProvider("fake", respond)
    ledger = await SpendLedger(lab_prices(), caps(), tmp_path / "spend.sqlite").open()
    models = ModelClient(ledger, lab_routing(**ROUTES), {"fake": provider})
    db = await CitationDB(tmp_path / "citations.sqlite").open()
    await manifest.backfill(store, db)
    sink = LocalRecordSink(tmp_path / "state")
    agent = CitationAgent(store=store, db=db, resolver=IdentifierResolver(db, ResolveSettings()),
                          settings=CitationSettings(), prompts=PromptLibrary(), records_dir=sink.records,
                          epoch_models=models, background_models=models)
    run = EpochRunner(store=store, models=models, prompts=PromptLibrary(), sink=sink, scratch_root=tmp_path / "s",
                      gates=MatchGates(), citations=agent)
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR, epoch_id="e-cit"))
    assert record.outcome == "blocked", record.error
    gate = record.checks[-1]
    assert gate.name == "Citations" and not gate.passed and "not_given" in gate.detail
    assert all(c.passed for c in record.checks[:-1])
    flagged = await db.flagged()
    assert any(f.artifact_key == "e-cit:path" for f in flagged) or any(
        i.code == "not_given" for i in record.citations.issues)
    # handoffs were checked as they happened, and the citation calls are in the epoch's spend
    assert await db.latest_for("e-cit:card") is not None and await db.latest_for("e-cit:pack") is not None
    assert any(u.role == "citation_check" for u in record.usage)
    verdict = faculty_verdict(epoch_id="e-cit", checks=record.checks, referees=record.lab.referees,
                              authors={"card": "anthropic", "work": "moonshot"}, decision=record.lab.decision,
                              chair=Review(reviewer="chair", family="anthropic", verdict="accept"),
                              reader=Review(reviewer="reader", family="zai", verdict="accept"))
    assert not verdict.counts and any("Citations" in f for f in verdict.findings)

    def respond_ok(role, system, user):
        if role == "engineering":
            return {**json.loads(json.dumps(script(role, system, user))), "already_exists": ["Ford and Roman 1995"]}
        return respond(role, system, user)

    provider.respond = respond_ok
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR, epoch_id="e-cit-ok"))
    assert record.outcome == "matched", [c.line() for c in record.checks]
    assert record.checks[-1].passed and record.citations.passed
    # the claim ledger fills its entailment check from the citation report, by claim id
    ledger = {c.claim_id: c for c in record.ledger.claims}
    assert record.ledger.citations == "applied"
    for claim_id in ("card.statement", "card.step:0", "card.input:a_m", "path.already_exists:0"):
        entailment = next(x for x in ledger[claim_id].checks if x.name == "entailment")
        assert entailment.state == "passed", (claim_id, entailment)


async def test_handoff_listener_runs_without_a_conversation_service_and_tracks_given_sources(tmp_path):
    agent, _, _, db = await make(tmp_path)
    log = HandoffLog(None, "e-h", CASIMIR, listener=agent.on_handoff)
    await log.record("research", "solver", pack(hit("ford1995#1", FORD1)), [])
    await log.record("solver", "validator_card", card(supported_by=["ford1995#0"]), [])
    rep = await db.latest_for("e-h:card")
    assert "not_given" in codes(rep.claims[0])  # ford1995#0 exists but was not in the pack
    assert (await db.latest_for("e-h:pack")).passed


# --------------------------------------------------------------------------- rooms and the sweep


async def test_room_messages_are_checked_in_batches(tmp_path):
    agent, judge, _, db = await make(tmp_path, room_batch_messages=2)
    conversations = await chat_service(tmp_path / "chat")
    turns = iter([
        {"content": "Ford and Roman showed negative energy is bounded.", "evidence_ids": ["ford1995#0"]},
        {"content": "The plates sit 1 um apart.", "evidence_ids": []},
        {"content": "Agreed.", "evidence_ids": [], "done": True},
    ])

    class Mixed:
        name = "fake"

        async def complete(self, *, model, system, user, max_tokens):
            if "citation checker" in system:
                return await judge.complete(model=model, system=system, user=user, max_tokens=max_tokens)
            t = next(turns, {"content": "", "pass": True})
            body = {"to": [], "reply_to": None, "pass": False, "done": False, **t}
            return ProviderReply(text=json.dumps(body), input_tokens=10, output_tokens=10)

    models = ModelClient(agent.background_models.ledger, agent.background_models.routing, {"fake": Mixed()})
    agent.background_models = models
    runner = RoomRunner(models, PromptLibrary(), conversations, agent)
    spec = RoomSpec(title="plates", topic="Casimir plates", max_turns=3,
                    participants=[Participant(name="ada", role="research"), Participant(name="bo", role="solver")],
                    evidence=[hit("ford1995#0", FORD0)])
    conv = await runner.run(await runner.open(spec), spec)
    reports = [r for r in await db.latest_reports() if r.conversation_id == conv.id]
    assert len(reports) == 2  # one full batch of two, then the rest when the room closed
    claims = {c.text: c for r in reports for c in r.claims}
    assert claims["Ford and Roman showed negative energy is bounded."].support.label == "supports"
    assert codes(claims["The plates sit 1 um apart."]) == ["uncited"]
    assert "Agreed." not in claims
    assert await db.get_cursor(f"room:{conv.id}") is not None
    # the sweep has nothing new to check in this room
    assert await agent._sweep_room(conversations, conv.id, agent.sweep_target()) == 0
    await conversations.close()


async def test_sweep_checks_unreported_epochs_once_and_retries_pending_ones(tmp_path):
    agent, _, _, _ = await make(tmp_path)
    sink = LocalRecordSink(tmp_path)
    p = pack(hit("ford1995#1", FORD1))
    record = EpochRecord(epoch_id="e-old", spec=EpochSpec(corpus="negative-energy", phenomenon=CASIMIR),
                         prompt_version=1, git_rev="x", started_at=datetime.now(UTC), finished_at=datetime.now(UTC),
                         outcome="refused", pack=p)
    await sink.save(record, build_manifest(record), {})
    assert await agent.sweep(sink) == {"epochs": 1, "room_batches": 0}
    saved = await sink.load("e-old")
    assert saved.citations is not None and saved.citations.passed
    assert any(i.code == "identifier_pending" for i in saved.citations.all_issues())
    assert await agent.sweep(sink) == {"epochs": 1, "room_batches": 0}  # pending DOI: retried

    async def fetch(url):
        return 200, CROSSREF_OK

    agent.resolver.fetcher = fetch
    agent.resolver.settings = agent.resolver.settings.model_copy(update={"online": True})
    assert await agent.sweep(sink) == {"epochs": 1, "room_batches": 0}
    assert await agent.sweep(sink) == {"epochs": 0, "room_batches": 0}  # resolved: nothing left to retry


@pytest.mark.parametrize("text", ["", "   "])
def test_blank_steps_are_not_claims(text):
    ex = extract(card(steps=[text]), known={"ford1995#1"})
    assert [d.claim_id for d in ex.claims] == ["card.statement"]


def test_message_extraction_skips_moderation():
    m = Message(id="m-1", conversation_id="r-1", sender="moderator", kind="moderation", content="next: ada 1 um")
    assert extract(m).claims == []


def test_abstract_rows_are_well_formed_evidence_ids():
    """The crawl and discovery write {key}#a abstract rows; citing one was blocked as unknown_id."""
    assert well_formed("openalex:W2808842871#a") and well_formed("openalex:W2923026222#27")
    assert not well_formed("openalex:W1#b") and not well_formed("openalex:W1") and not well_formed("a b#1")


def test_a_manifest_miss_is_rechecked_once_the_manifest_catches_up():
    report = CitationReport(report_id="cit-x", artifact_kind="epoch", artifact_key="e:epoch", artifact_sha256="s",
                            checker_version=CHECKER_VERSION,
                            issues=[Issue(code="not_in_manifest", severity="block", evidence_id="k#1", detail="")])
    assert needs_retry(report)


def test_reports_from_before_the_arxiv_doi_fix_are_rechecked():
    """WM-1 (20261210T160147Z-76b707) was blocked by identifier_not_found on arXiv DataCite DOIs; #64 fixed the
    resolver but stored reports are re-checked only on a new checker version, so the block stayed."""
    old = CitationReport(report_id="cit-wm1", artifact_kind="epoch", artifact_key="e:epoch", artifact_sha256="s",
                         checker_version=2,
                         issues=[Issue(code="identifier_not_found", severity="block", evidence_id="arxiv-x#1",
                                       detail="10.48550/arXiv.2501.00001")])
    assert CHECKER_VERSION >= 3 and needs_retry(old)


def test_a_recheck_replaces_the_stale_citations_check():
    """After #66 re-checked WM-1, its report passed but the epoch's Citations check still showed the old block."""
    from datetime import UTC, datetime  # noqa: PLC0415 - only this test builds a record

    from research.checks import CheckResult  # noqa: PLC0415
    from research.citations.agent import refresh_citation_check, stale_citation_check  # noqa: PLC0415
    from research.epoch import EpochRecord, EpochSpec  # noqa: PLC0415

    record = EpochRecord(
        epoch_id="20261210T160147Z-76b707", spec=EpochSpec(corpus="energy-grid", phenomenon="world models"),
        prompt_version=1, git_rev="abc", started_at=datetime(2026, 12, 10, 16, tzinfo=UTC),
        checks=[CheckResult(name="Pack", passed=True),
                CheckResult(name="Citations", passed=False, detail="3 blocking (identifier_not_found)")])
    record.citations = CitationReport(report_id="cit-wm1", artifact_kind="epoch", artifact_key="e:epoch",
                                      artifact_sha256="s", passed=True)
    assert stale_citation_check(record)
    refresh_citation_check(record)
    assert not stale_citation_check(record)
    cit = [c for c in record.checks if c.name == "Citations"]
    assert len(cit) == 1 and cit[0].passed and "re-checked" in cit[0].detail
    assert [c.name for c in record.checks] == ["Pack", "Citations"]


def test_a_failing_recheck_with_a_different_summary_is_also_refreshed():
    """The 7 PM grid epoch failed before and after its re-check, but on 1 real block, not the 70 false ones."""
    from datetime import UTC, datetime  # noqa: PLC0415 - only these tests build records

    from research.checks import CheckResult  # noqa: PLC0415
    from research.citations.agent import refresh_citation_check, stale_citation_check  # noqa: PLC0415
    from research.epoch import EpochRecord, EpochSpec  # noqa: PLC0415

    record = EpochRecord(
        epoch_id="20261210T000026Z-b7f112", spec=EpochSpec(corpus="energy-grid", phenomenon="grid resonance"),
        prompt_version=1, git_rev="abc", started_at=datetime(2026, 12, 10, tzinfo=UTC),
        checks=[CheckResult(name="Citations", passed=False,
                            detail="15 claims, 7 sources; 70 blocking (not_in_manifest)")])
    record.citations = CitationReport(report_id="cit-b7", artifact_kind="epoch", artifact_key="e:epoch",
                                      artifact_sha256="s", passed=False)
    assert stale_citation_check(record)
    refresh_citation_check(record)
    assert not stale_citation_check(record) and "70 blocking" not in record.checks[0].detail



async def test_room_claims_are_listed_but_never_blocking(tmp_path):
    """13 of Overview's 14 blocking flags were 'uncited' room messages from rooms with no evidence attached; room
    reports are advisory, so only epoch artifacts (the card) may block."""
    from research.citations.models import ClaimCheck  # noqa: PLC0415

    db = await CitationDB(tmp_path / "citations.sqlite").open()
    try:
        issue = Issue(code="uncited", severity="block", evidence_id=None, detail="no citation")
        for kind, key in (("chat", "room:r-1:m-1"), ("card", "e1:card")):
            await db.save_report(CitationReport(
                report_id=f"cit-{kind}", artifact_kind=kind, artifact_key=key, artifact_sha256=kind,
                epoch_id="e1", claims=[ClaimCheck(claim_id=f"{kind}:0", text="a claim", issues=[issue])]))
        rows = {r.artifact_kind: r for r in await db.flagged()}
        assert rows["chat"].codes == ["uncited"] and not rows["chat"].blocking
        assert rows["card"].blocking
        assert [r.artifact_kind for r in await db.flagged(blocking_only=True)] == ["card"]
    finally:
        await db.close()
