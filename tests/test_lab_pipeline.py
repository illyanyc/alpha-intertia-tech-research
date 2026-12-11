"""A full epoch through the lab tiers, with scripted models and fake gates. No network."""

import json
import re

import pytest

import research.lab.pipeline as pipeline
from agentfakes import seeded_store
from labfakes import lab_client, lab_routing
from research.agents.base import AgentDeps
from research.epoch import EpochRunner, EpochSpec, LocalRecordSink
from research.gates import statement_sha256
from research.lab.agents import run_referee
from research.lab.faculty import run_faculty
from research.lab.lean_batch import LeanBatchQueue
from research.models import (
    Agenda,
    EpochDecision,
    EvidencePack,
    FacultyVerdict,
    LeanClaimCheck,
    LeanResult,
    MechanismCard,
    ModelRun,
    RefereeReport,
    ReviewProposal,
)
from research.prompting import PromptLibrary

CASIMIR = "Casimir pressure between ideal parallel plates at fixed separation."
TRAVEL = "Use a quantum computer to send a person into the past."


def ids_in(user: str) -> list[str]:
    return re.findall(r'"id":"([^"]+)"', user)


CARD = {"corpus": "negative-energy", "phenomenon": CASIMIR, "refused": False,
        "statement": "Static negative energy density between plates.", "steps": ["vacuum modes"],
        "constraints": ["ideal conductors"], "supported_by": ["ford1995#1"], "ruled_out_by": [],
        "falsifier": "measure pressure at 1 um", "math_claims": [],
        "inputs": [{"name": "a_m", "unit": "m", "value": 1e-6, "source_hit_ids": ["ford1995#1"]}],
        "predictions": {"pressure_pa": -0.0013}, "prediction_units": {"pressure_pa": "Pa"}, "confidence": "low"}
PATH = {"refused": False, "artifact": "plate-gap pressure rig", "already_exists": ["AFM Casimir setups"],
        "next_experiment": "measure at 1 um", "claims_refused": [], "who_it_is_for": "metrology labs",
        "risks": ["patch potentials"], "research_callback": None}


def lab_script(*, card_verdicts=("accept",), work_verdict="accept", worth_continuing=False, decision="ship-candidate",
               card=CARD, phenomenon=CASIMIR, corpus="negative-energy", critical=()):
    card_verdicts = list(card_verdicts)

    def respond(role, system, user):
        if role == "pi":
            if "This is the Agenda call" in user:
                return {"corpus": corpus, "phenomenon": phenomenon, "question": "What sets the sign of the energy?",
                        "worth_continuing": worth_continuing, "critical_claims": list(critical)}
            return {"decision": decision, "rationale": "checks and referees agree"}
        if role == "research":
            if "Step 1 of 2" in user:
                return {"queries": ["Casimir negative energy plates"]}
            ids = ids_in(user)
            return {"support": [i for i in ids if i.endswith("#1")], "contradict": [],
                    "context": [i for i in ids if i.endswith("#0")], "gaps": []}
        if role == "solver":
            return card
        if role == "validator":
            if "Artifact under review: card" in user:
                v = card_verdicts.pop(0) if len(card_verdicts) > 1 else card_verdicts[0]
            else:
                v = work_verdict
            objections = [] if v in ("accept", "minor") else [{"target": "step:0", "text": "no quote for this"}]
            return {"verdict": v, "objections": objections, "summary": f"{v} after checking the quotes"}
        if role == "formalizer":
            return {"claims": [{"index": 0, "lean_statement": "theorem zeta_neg3 : (1 : ℚ) / 120 = 1 / 120"}]}
        if role == "engineering":
            return PATH
        raise AssertionError(f"unexpected role {role}")

    return respond


class MatchGates:
    def __init__(self, lean_ok=True):
        self.lean_ok = lean_ok
        self.lean_models: list[str | None] = []

    async def lean(self, deps, card, model=None):
        self.lean_models.append(model)
        ok = self.lean_ok or model is not None
        claims = [c.model_copy(update={"status": "proved" if ok else "failed"})
                  if c.kind == "pure_math" and c.lean_statement else c for c in card.math_claims]
        locked = any(c.lean_statement for c in claims)
        checks = [LeanClaimCheck(name="claim", statement_sha256=statement_sha256(c.lean_statement), challenge="",
                                 kernel=ok) for c in claims if c.lean_statement]
        return card.model_copy(update={"math_claims": claims}), LeanResult(
            required=locked, files=[], ok=ok and locked, log_excerpt="fake lean", claims=checks)

    async def model(self, deps, card):
        return ModelRun(required=True, notebook="nb.ipynb", library="numpy-scipy", predicted=card.predictions,
                        observed=card.predictions, matched=True, log_excerpt="match; moved")


async def lab_runner(tmp_path, respond, routing=None, gates=None, **cap_kw):
    store, _ = await seeded_store()
    models, provider = await lab_client(tmp_path, respond, routing, **cap_kw)
    run = EpochRunner(store=store, models=models, prompts=PromptLibrary(), sink=LocalRecordSink(tmp_path / "state"),
                      scratch_root=tmp_path / "scratch", gates=gates or MatchGates(),
                      lean_queue=LeanBatchQueue(tmp_path / "lean-batch"))
    return run, provider


def models_by_role(provider):
    out: dict[str, set[str]] = {}
    for c in provider.calls:
        out.setdefault(c["role"], set()).add(c["model"])
    return out


async def test_full_lab_epoch_routes_each_tier_and_releases_the_holds(tmp_path):
    run, provider = await lab_runner(tmp_path, lab_script())
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR, epoch_id="e-lab"))
    assert record.outcome == "matched", record.error
    by_role = models_by_role(provider)
    assert by_role["pi"] == {"anth-fable"} and by_role["research"] == {"deepseek"}
    assert by_role["solver"] == {"anth-opus"} and by_role["engineering"] == {"kimi"}
    validators = [c for c in provider.calls if c["role"] == "validator"]
    assert [c["model"] for c in validators] == ["kimi", "anth-sonnet"]  # A on the card, B on the work
    lab = record.lab
    assert lab.agenda.question.startswith("What sets") and lab.decision.decision == "ship-candidate"
    assert [(r.artifact, r.family, r.author_family) for r in lab.referees] == [
        ("card", "moonshot", "anthropic"), ("work", "anthropic", "moonshot")]
    assert lab.authors == {"card": "anth-opus", "work": "kimi"}
    assert record.budget.epoch_usd_reserved == 0  # both audit holds released
    assert all(c.passed for c in record.checks), [c.line() for c in record.checks]
    # Validator A never sees the author's reasoning trace
    assert all("thinking about" not in c["user"] for c in validators)


async def test_faculty_signs_off_through_the_reviewer_model(tmp_path):
    run, _ = await lab_runner(tmp_path, lab_script())
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))

    class Reader:
        roles: list[str] = []

        async def complete(self, epoch_id, system, user, *, role="review"):
            self.roles.append(role)
            assert "You are the independent faculty reader" in system and "referee_reports" in user
            return json.dumps({"approve": True, "findings": [], "rubber_stamps": []})

    proposal = ReviewProposal(epoch_id=record.epoch_id, passed=[c.line() for c in record.checks], failed=[],
                              prompt_edits={}, tool_notes=[], code_notes=[], adopt=False)
    reader = Reader()
    verdict = await run_faculty(reader, record, proposal, lab_routing())
    assert reader.roles == ["faculty_reader"]
    assert verdict.counts and verdict.ships and not verdict.needs_owner
    split = await run_faculty(reader, record, proposal.model_copy(update={"failed": ["chair: overclaims"]}),
                              lab_routing())
    assert split.needs_owner and not split.ships


async def test_rejected_revision_with_worth_continuing_buys_one_pi_rewrite(tmp_path):
    respond = lab_script(card_verdicts=("reject", "reject", "accept"), worth_continuing=True, decision="continue")
    run, provider = await lab_runner(tmp_path, respond)
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    assert record.outcome == "matched", record.error
    solver_models = [c["model"] for c in provider.calls if c["role"] == "solver"]
    assert solver_models == ["anth-opus", "anth-opus", "anth-fable"]  # first try, revision, PI rewrite
    assert record.lab.escalations == ["card rewrite"]
    assert [r.round for r in record.lab.referees if r.artifact == "card"] == [1, 2, 3]
    assert record.lab.authors["card"] == "anth-fable"


async def test_rejected_revision_ends_the_line_without_postdocs(tmp_path):
    run, provider = await lab_runner(tmp_path, lab_script(card_verdicts=("reject",), decision="kill"))
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    assert record.outcome == "blocked" and record.path.refused
    assert not {"formalizer", "engineering"} & {c["role"] for c in provider.calls}
    assert record.lab.escalations == [] and record.lab.decision.decision == "kill"
    assert any("line ended" in n for n in record.lab.notes)


async def test_a_card_still_major_after_revision_is_computed_but_cannot_match(tmp_path):
    """10-11 Dec 2026: 24 of 25 grid epochs ended at Validator A 'major' after one revision, so no G-1/G-2
    notebook ever ran and the night's $88 bought no numbers."""
    run, provider = await lab_runner(tmp_path, lab_script(card_verdicts=("major",), decision="continue"))
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    assert record.model is not None and record.model.matched  # the notebook ran and reproduced the card
    assert record.outcome == "blocked", record.error
    assert {"engineering"} <= {c["role"] for c in provider.calls}
    assert [r.verdict for r in record.lab.referees if r.artifact == "card"] == ["major", "major"]
    assert any("computed anyway, cannot ship" in n for n in record.lab.notes)


async def test_pi_cannot_call_ship_candidate_over_a_reject(tmp_path):
    respond = lab_script(card_verdicts=("reject",), decision="ship-candidate")
    run, _ = await lab_runner(tmp_path, respond)
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    assert record.outcome == "error" and "ship-candidate" in record.error


async def test_refused_card_skips_validator_b(tmp_path):
    refused = {"corpus": "quantum", "phenomenon": TRAVEL, "refused": True, "statement": "no resource-to-effect hit",
               "steps": [], "constraints": [], "supported_by": [], "ruled_out_by": [], "falsifier": "",
               "math_claims": [], "inputs": [], "predictions": {}, "prediction_units": {}, "confidence": "none"}
    respond = lab_script(card=refused, phenomenon=TRAVEL, corpus="quantum", decision="kill")
    run, provider = await lab_runner(tmp_path, respond)
    record = await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL))
    assert record.outcome == "refused", record.error
    assert [r.artifact for r in record.lab.referees] == ["card"]
    assert "work" not in record.lab.authors


async def test_quote_match_failure_reruns_research_on_the_fallback(tmp_path, monkeypatch):
    real = pipeline.check_pack
    calls = iter([False])

    async def flaky(pack, store):
        result = await real(pack, store)
        return result.model_copy(update={"passed": next(calls, True), "detail": "quote mismatch"})

    monkeypatch.setattr(pipeline, "check_pack", flaky)
    run, provider = await lab_runner(tmp_path, lab_script())
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    assert [c["model"] for c in provider.calls if c["role"] == "research"] == ["deepseek"] * 2 + ["anth-haiku"] * 2
    assert any("rerun on anth-haiku" in n for n in record.lab.notes)


async def test_failed_lean_claims_queue_for_leanstral_when_the_batch_is_on(tmp_path):
    card = {**CARD, "math_claims": [{"kind": "pure_math", "english": "zeta(-3) = 1/120", "status": "unverified"}]}
    routing = lab_routing(lean_batch={"enabled": True})
    gates = MatchGates(lean_ok=False)
    run, _ = await lab_runner(tmp_path, lab_script(card=card, decision="continue"), routing=routing, gates=gates)
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    assert record.lab.lean_batch_queued == ["theorem zeta_neg3 : (1 : ℚ) / 120 = 1 / 120"]
    assert [j.statement for j in LeanBatchQueue(tmp_path / "lean-batch").pending()] == record.lab.lean_batch_queued
    assert gates.lean_models == [None] and record.lab.escalations == []


async def test_critical_lean_claim_escalates_to_the_pi_model_when_the_batch_is_off(tmp_path):
    card = {**CARD, "math_claims": [{"kind": "pure_math", "english": "zeta(-3) = 1/120", "status": "unverified"}]}
    gates = MatchGates(lean_ok=False)
    respond = lab_script(card=card, decision="continue", critical=("zeta(-3) = 1/120",))
    run, _ = await lab_runner(tmp_path, respond, gates=gates)
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    assert gates.lean_models == [None, "anth-fable"]
    assert record.lab.escalations == ["critical Lean claim"]
    assert record.card.math_claims[0].status == "proved" and record.lean.ok
    assert [c.kernel for c in record.lean.claims] == [True]  # the escalated proof replaced the failed record
    math = next(c for c in record.ledger.claims if c.claim_id == "card.math:0")
    assert math.status == "verified" and math.verified_by == "runner:lean_kernel,statement_locked"


async def test_audit_holds_block_workers_from_spending_the_audit_money(tmp_path):
    routing = lab_routing(lab={"pi_decision_hold_usd": 5.0, "faculty_hold_usd": 0.0})
    run, provider = await lab_runner(tmp_path, lab_script(), routing=routing, epoch_usd=5.0)
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    assert record.outcome == "budget"
    assert provider.calls == []  # nothing ran: the PI's agenda call did not fit beside the hold
    assert record.budget.epoch_usd_reserved == 0


def test_lab_types_carry_no_cap_values():
    for model in (Agenda, RefereeReport, EpochDecision, FacultyVerdict):
        assert not [f for f in model.model_fields if "usd" in f or "cap" in f], model.__name__


@pytest.mark.parametrize("role", ["validator_card", "validator_work"])
async def test_validator_objections_must_point_at_the_artifact(tmp_path, role):
    answers = iter([{"verdict": "major", "objections": [{"target": "invented#9", "text": "x"}]},
                    {"verdict": "major", "objections": [{"target": "step:0", "text": "x"}]}])
    store, _ = await seeded_store()
    models, _ = await lab_client(tmp_path, lambda r, s, u: next(answers))
    deps = AgentDeps(epoch_id="e", store=store, models=models, prompts=PromptLibrary())
    card = MechanismCard.model_validate(CARD)
    pack = EvidencePack(corpus="negative-energy", phenomenon=CASIMIR, support=[], contradict=[], context=[], gaps=[])
    artifact = "card" if role == "validator_card" else "work"
    rep = await run_referee(deps, role, artifact, card=card, pack=pack, checks=[], author_model="anth-opus")
    assert rep.objections[0].target == "step:0" and rep.referee == role
