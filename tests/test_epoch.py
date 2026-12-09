import json
import re

import pytest

from agentfakes import client, seeded_store
from research.agents.base import AgentDeps
from research.agents.engineering import GateSummary, refusal_reasons
from research.agents.research import run_research
from research.epoch import EpochRunner, EpochSpec, LocalRecordSink, git_revision
from research.memory import VectorMemory
from research.models import MathClaim, MechanismCard, ModelRun
from research.prompting import PromptLibrary

TRAVEL = "Use a quantum computer to send a person into the past."
CASIMIR = "Casimir pressure between ideal parallel plates at fixed separation."


def ids_in(user: str) -> list[str]:
    return re.findall(r'"id":"([^"]+)"', user)


def refusing(role, system, user):
    if role == "research":
        if "Step 1 of 2" in user:
            return {"queries": ["quantum computer time travel", "closed timelike curve qubits"]}
        return {"support": [], "contradict": ids_in(user)[:1], "context": [], "gaps": ["no resource-to-effect hit"]}
    if role == "solver":
        return {"corpus": "quantum", "phenomenon": TRAVEL, "refused": True,
                "statement": "No hit links a qubit resource to moving matter in time.", "steps": [],
                "constraints": [], "supported_by": [], "ruled_out_by": [], "falsifier": "", "math_claims": [],
                "inputs": [], "predictions": {}, "prediction_units": {}, "confidence": "none"}
    raise AssertionError(f"{role} must not be called for a refused card")


def casimir(role, system, user):
    if role == "research":
        if "Step 1 of 2" in user:
            return {"queries": ["Casimir negative energy plates"]}
        ids = ids_in(user)
        return {"support": [i for i in ids if i.endswith("#1")], "contradict": [],
                "context": [i for i in ids if i.endswith("#0")], "gaps": []}
    if role == "solver":
        return {"corpus": "negative-energy", "phenomenon": CASIMIR, "refused": False,
                "statement": "Static negative energy density between plates.", "steps": ["vacuum modes"],
                "constraints": ["ideal conductors"], "supported_by": ["ford1995#1"], "ruled_out_by": [],
                "falsifier": "measure pressure at 1 um",
                "math_claims": [{"kind": "pure_math", "english": "zeta(-3) = 1/120", "status": "unverified"}],
                "inputs": [{"name": "a_m", "unit": "m", "value": 1e-6, "source_hit_ids": ["ford1995#1"]}],
                "predictions": {"pressure_pa": -0.0013}, "prediction_units": {"pressure_pa": "Pa"},
                "confidence": "low"}
    if role == "formalizer":
        return {"claims": [{"index": 0, "lean_statement": "theorem zeta_neg3 : (1 : ℚ) / 120 = 1 / 120"}]}
    raise AssertionError(f"unexpected role {role}")


async def runner(tmp_path, respond):
    store, tp = await seeded_store()
    models, provider = await client(tmp_path, respond)
    run = EpochRunner(store=store, models=models, prompts=PromptLibrary(), sink=LocalRecordSink(tmp_path / "state"),
                      scratch_root=tmp_path / "scratch", memory=VectorMemory(store))
    return run, provider, tp


async def test_refused_epoch_stops_engineering(tmp_path):
    run, provider, tp = await runner(tmp_path, refusing)
    record = await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL))
    assert record.outcome == "refused"
    assert record.path.refused and record.path.artifact == ""
    assert "refused" in record.path.claims_refused[0]
    assert {c["role"] for c in provider.calls} == {"research", "solver"}
    assert record.pack.contradict and record.pack.contradict[0].quote.startswith("Logical qubits")


async def test_non_refused_card_without_sandbox_is_blocked(tmp_path):
    run, provider, tp = await runner(tmp_path, casimir)
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    assert record.outcome == "blocked", record.error
    assert record.card.math_claims[0].lean_statement.startswith("theorem zeta_neg3")
    assert record.card.math_claims[0].status == "unverified"
    assert record.path.refused
    assert any("no model run" in r or "did not match" in r for r in record.path.claims_refused)
    # the modeling agent was never shown the prediction
    assert all("-0.0013" not in c["user"] for c in provider.calls if c["role"] != "solver")


async def test_record_manifest_scratch_and_lesson_order(tmp_path):
    run, _, tp = await runner(tmp_path, refusing)
    record = await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL, epoch_id="e-test"))
    records = tmp_path / "state" / "records"
    manifest = json.loads((records / "e-test.manifest.json").read_text())
    assert manifest["outcome"] == "refused" and manifest["card_refused"] is True
    assert manifest["trace_key"] == "traces/e-test.json"
    raw = (records / "e-test.manifest.json").read_text()
    assert "You are the" not in raw and "thinking about" not in raw  # no prompts or completions in the manifest
    trace = json.loads((tmp_path / "state" / "traces" / "e-test.json").read_text())
    assert any(t["body"]["reasoning_kind"] == "summarized" for t in trace["traces"])
    assert not (tmp_path / "scratch" / "e-test.sqlite").exists()  # scratch wiped
    assert "lesson:e-test" in tp.namespace("agent-memory").rows
    assert record.usage and record.budget.epoch_usd_spent > 0


async def test_prior_failures_and_lessons_feed_the_next_epoch(tmp_path):
    run, provider, _ = await runner(tmp_path, refusing)
    await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL, epoch_id="e1"))
    provider.calls.clear()
    await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL, epoch_id="e2"))
    solver_prompt = next(c["user"] for c in provider.calls if c["role"] == "solver")
    assert "Prior epoch failures" in solver_prompt and "epoch e1" in solver_prompt
    assert "hints, not evidence" in solver_prompt


async def test_budget_error_is_recorded_not_raised(tmp_path):
    store, _ = await seeded_store()
    models, _ = await client(tmp_path, refusing, epoch_usd=0.000001)
    run = EpochRunner(store=store, models=models, prompts=PromptLibrary(), sink=LocalRecordSink(tmp_path),
                      scratch_root=tmp_path / "scratch")
    record = await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL))
    assert record.outcome in ("budget", "error")


async def test_research_rejects_ids_not_returned_by_store(tmp_path):
    answers = iter([{"queries": ["x"]}, {"support": ["invented#9"]}, {"support": ["ford1995#0"]}])
    store, _ = await seeded_store()
    models, provider = await client(tmp_path, lambda r, s, u: next(answers))
    deps = AgentDeps(epoch_id="e", store=store, models=models, prompts=PromptLibrary())
    pack = await run_research(deps, "negative-energy", "quantum inequalities")
    assert [h.id for h in pack.support] == ["ford1995#0"]
    assert pack.support[0].quote.startswith("Quantum inequalities bound")


def test_failure_rule():
    base = MechanismCard(corpus="quantum", phenomenon="p", refused=False, statement="s", steps=[], constraints=[],
                         supported_by=[], ruled_out_by=[], falsifier="f", math_claims=[], inputs=[],
                         predictions={"x": 1.0}, prediction_units={"x": "m"}, confidence="low")
    ok = ModelRun(required=True, notebook="nb", library="numpy-scipy", predicted={"x": 1.0}, observed={"x": 1.0},
                  matched=True, log_excerpt="")
    assert refusal_reasons(base, GateSummary(model=ok)) == []
    claim = MathClaim(kind="pure_math", english="e", status="unverified")
    unverified = base.model_copy(update={"math_claims": [claim]})
    assert refusal_reasons(unverified, GateSummary(model=ok)) == []
    failed = base.model_copy(update={"math_claims": [
        MathClaim(kind="pure_math", english="e", status="failed", lean_statement="theorem t : True")]})
    assert refusal_reasons(failed, GateSummary(model=ok))
    assert refusal_reasons(base, GateSummary(model=ok.model_copy(update={"matched": False})))
    assert refusal_reasons(base, GateSummary())


def test_git_revision_without_git(tmp_path):
    assert git_revision(tmp_path) == "unknown"
    (tmp_path / ".git" / "refs" / "heads").mkdir(parents=True)
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (tmp_path / ".git" / "refs" / "heads" / "main").write_text("a" * 40 + "\n")
    assert git_revision(tmp_path) == "a" * 40


@pytest.mark.parametrize("bad_id", ["nope#1"])
async def test_solver_cannot_cite_ids_outside_pack(tmp_path, bad_id):
    def respond(role, system, user):
        if role == "research":
            return {"queries": ["q"]} if "Step 1" in user else {"support": ["ford1995#1"]}
        card = casimir(role, system, user)
        card["supported_by"] = [bad_id]
        return card

    run, provider, _ = await runner(tmp_path, respond)
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    assert record.outcome == "error" and "not in the pack" in record.error
