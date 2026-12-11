import pytest

from agentfakes import client, seeded_store
from research.agents.base import AgentDeps
from research.agents.modeling import blind_task, given_values
from research.epoch import EpochRunner, EpochSpec, LocalRecordSink
from research.gates import (
    SandboxGates,
    build_lean_file,
    close,
    evaluate_lean_output,
    last_json_object,
    perturbed_inputs,
    predicted_literals,
    static_lean_check,
)
from research.models import InputParam, MathClaim, MechanismCard
from research.prompting import PromptLibrary
from research.sandbox import JobResult, JobSpec, RunOutput
from test_epoch import CASIMIR, casimir
from test_sandbox import unsafe_client

STATEMENT = "theorem two_add_two : (2 : ℕ) + 2 = 4"
CASIMIR_CELLS = [
    "import json, math\ninputs = json.load(open('inputs.json'))",
    "hbar = 1.054571817e-34\nc = 299792458.0\na = inputs['a_m']\n"
    "p = -(math.pi ** 2) * hbar * c / (240 * a ** 4)\nprint(json.dumps({'pressure_pa': p}))",
]


def lean_result(stdout: str, code: int = 0) -> JobResult:
    return JobResult(id="abcdef12", kind="lean", ok=code == 0, runs=[RunOutput(exit_code=code, stdout=stdout,
                     stderr="")], backend="test", elapsed_s=0.1)


def test_lean_file_and_static_checks():
    text = build_lean_file(STATEMENT, "by norm_num")
    assert text.startswith("import Mathlib\n\ntheorem two_add_two")
    assert text.rstrip().endswith("#print axioms two_add_two")
    assert static_lean_check(text, STATEMENT) is None
    assert "sorry" in static_lean_check(build_lean_file(STATEMENT, "by sorry"), STATEMENT)
    assert "differ" in static_lean_check(text, "theorem two_add_two : (2 : ℕ) + 2 = 5")
    sneaky = build_lean_file(STATEMENT, "by norm_num\n\ntheorem extra : True := trivial")
    assert "one declaration" in static_lean_check(sneaky, STATEMENT)


@pytest.mark.parametrize(("stdout", "code", "ok"), [
    ("'two_add_two' depends on axioms: [propext, Classical.choice, Quot.sound]", 0, True),
    ("'two_add_two' does not depend on any axioms", 0, True),
    ("'two_add_two' depends on axioms: [propext, sorryAx]", 0, False),
    ("Claim.lean:3:0: warning: declaration uses 'sorry'\n'two_add_two' depends on axioms: [sorryAx]", 0, False),
    ("Claim.lean:4:2: error: unsolved goals", 1, False),
    ("", 0, False),
])
def test_lean_output_evaluation(stdout, code, ok):
    assert evaluate_lean_output(lean_result(stdout, code), "two_add_two")[0] is ok


def test_literal_scan_and_comparison():
    assert predicted_literals("x = 1.3e-3 * 2", {"p": -0.0013}) == ["1.3e-3"]
    assert predicted_literals("x = 0.0013", {"p": -0.0013}) == ["0.0013"]
    assert predicted_literals("x = 0", {"p": 0.0}) == []
    assert predicted_literals("hbar = 1.054571817e-34", {"p": -0.0013}) == []


def test_a_threshold_the_question_states_is_not_a_leak():
    """Epoch ef52b0 (WM-1): the card predicted N_pairs = 2, and the notebook had to write the pass rule's
    "ratio at most 2x"; the guard rejected the notebook for it."""
    wm = card(phenomenon=CASIMIR + "\n\nPass if: at least 2 matched pairs with compute within 2x.",
              predictions={"n_pairs": 2.0, "gap": 0.31}, prediction_units={"n_pairs": "count", "gap": "1"},
              steps=["Count pairs whose compute ratio is at most 2x; the gap is 0.31."])
    assert 2.0 in given_values(wm)
    assert predicted_literals("ratio <= 2.0\ngap = 0.31", wm.predictions, given_values(wm)) == ["0.31"]
    assert blind_task(wm).method == ["Count pairs whose compute ratio is at most 2x; the gap is [hidden]."]


def test_a_prediction_equal_to_a_declared_input_is_not_a_leak():
    """Epoch 129541 (WM-4): the null model's predicted accuracy is the cited chance level, input
    pairwise_chance = 0.5, so the notebook's 0.5 was rejected as a leaked prediction."""
    cells = "chance = 0.5\nthreshold = 0.9"
    predicted = {"null_accuracy": 0.5, "permanence_accuracy": 0.9}
    assert predicted_literals(cells, predicted, [0.5]) == ["0.9"]
    assert predicted_literals(cells, predicted) == ["0.5", "0.9"]
    assert close(0.0, 0.0) and close(1e-10, 0.0) and not close(1e-3, 0.0)
    assert close(-0.0013001, -0.0013) and not close(-0.0014, -0.0013)
    assert last_json_object("noise\n{\"a\": 1}\n") == {"a": 1.0}
    assert last_json_object("{\"a\": null}") == {"a": None}
    assert last_json_object("no json") is None


class CannedLean:
    """Lean jobs get canned compiler output; notebook jobs go to the real inline worker."""

    def __init__(self, notebook_client, lean_stdout: str) -> None:
        self.notebook_client = notebook_client
        self.lean_stdout = lean_stdout
        self.jobs: list[JobSpec] = []

    async def run(self, job: JobSpec) -> JobResult:
        self.jobs.append(job)
        if job.kind == "lean":
            return lean_result(self.lean_stdout)
        return await self.notebook_client.run(job)


def card(**kw) -> MechanismCard:
    base = dict(corpus="negative-energy", phenomenon=CASIMIR, refused=False, statement="s", steps=[],
                constraints=[], supported_by=[], ruled_out_by=[], falsifier="f",
                math_claims=[MathClaim(kind="pure_math", english="2+2=4", status="unverified",
                                       lean_statement=STATEMENT)],
                inputs=[InputParam(name="a_m", unit="m", value=1e-6, source_hit_ids=[])],
                predictions={"pressure_pa": -0.0013}, prediction_units={"pressure_pa": "Pa"}, confidence="low")
    return MechanismCard(**{**base, **kw})


async def deps_with(tmp_path, respond):
    store, _ = await seeded_store()
    models, provider = await client(tmp_path, respond)
    return AgentDeps(epoch_id="e1", store=store, models=models, prompts=PromptLibrary()), provider


def modeling_reply(cells):
    def respond(role, system, user):
        if role == "lean":
            return {"proof": "by norm_num"}
        assert role == "modeling"
        assert "-0.0013" not in user and "0.0013" not in user  # blinded
        return {"library": "numpy-scipy", "cells": cells}
    return respond


async def test_lean_gate_proves_and_rejects_bad_axioms(tmp_path):
    deps, _ = await deps_with(tmp_path, modeling_reply(CASIMIR_CELLS))
    good = SandboxGates(CannedLean(None, "'two_add_two' depends on axioms: [propext]"), tmp_path / "nb")
    out, res = await good.lean(deps, card())
    assert res.required and res.ok and out.math_claims[0].status == "proved"

    bad = SandboxGates(CannedLean(None, "'two_add_two' depends on axioms: [sorryAx]"), tmp_path / "nb")
    out, res = await bad.lean(deps, card())
    assert res.required and not res.ok and out.math_claims[0].status == "failed"
    assert len(res.files) == 2  # retried once with feedback


async def test_a_prover_that_returns_no_proof_fails_only_its_claim(tmp_path):
    """Epochs d1f757 and b3e6ab: the prover thought past its output ceiling on one claim, and the
    JSONRepairFailed ended the whole epoch before the notebook ran."""
    hard = "theorem hard_one : (3 : ℕ) + 3 = 6"

    def respond(role, system, user):
        assert role == "lean"
        return {"proof": "by sorry"} if "hard_one" in user else {"proof": "by norm_num"}

    deps, _ = await deps_with(tmp_path, respond)
    c = card(math_claims=[MathClaim(kind="pure_math", english="3+3=6", status="unverified", lean_statement=hard),
                          MathClaim(kind="pure_math", english="2+2=4", status="unverified",
                                    lean_statement=STATEMENT)])
    gates = SandboxGates(CannedLean(None, "'two_add_two' depends on axioms: [propext]"), tmp_path / "nb")
    out, res = await gates.lean(deps, c)
    assert [m.status for m in out.math_claims] == ["failed", "proved"]
    assert not res.ok and "hard_one: failed" in res.log_excerpt and "no proof returned" in res.log_excerpt


async def test_unformalized_claim_is_not_sent_to_lean(tmp_path):
    deps, provider = await deps_with(tmp_path, modeling_reply(CASIMIR_CELLS))
    sandbox = CannedLean(None, "")
    c = card(math_claims=[MathClaim(kind="pure_math", english="vague", status="unverified")])
    out, res = await SandboxGates(sandbox, tmp_path / "nb").lean(deps, c)
    assert not res.required and out.math_claims[0].status == "unverified" and sandbox.jobs == []


async def test_model_gate_matches_and_perturbation_moves(tmp_path):
    deps, _ = await deps_with(tmp_path, modeling_reply(CASIMIR_CELLS))
    gates = SandboxGates(CannedLean(unsafe_client(tmp_path), ""), tmp_path / "nb")
    run = await gates.model(deps, card())
    assert run.matched, run.log_excerpt
    assert run.observed["pressure_pa"] == pytest.approx(-0.0013, rel=1e-2)
    assert "moved" in run.log_excerpt and run.notebook.endswith("e1.ipynb")


async def test_model_gate_rejects_predicted_literal(tmp_path):
    cheat = ["import json\nprint(json.dumps({'pressure_pa': -0.0013}))"]
    deps, _ = await deps_with(tmp_path, modeling_reply(cheat))
    sandbox = CannedLean(unsafe_client(tmp_path), "")
    run = await SandboxGates(sandbox, tmp_path / "nb").model(deps, card())
    assert not run.matched and "predicted literals" in run.log_excerpt and sandbox.jobs == []


async def test_model_gate_requires_output_to_move(tmp_path):
    constant = ["import json, math\nprint(json.dumps({'pressure_pa': -(math.pi**2) * 1.054571817e-34 * "
                "299792458.0 / (240 * 1e-24)}))"]
    deps, _ = await deps_with(tmp_path, modeling_reply(constant))
    run = await SandboxGates(CannedLean(unsafe_client(tmp_path), ""), tmp_path / "nb").model(deps, card())
    assert not run.matched and "did not move" in run.log_excerpt


async def test_full_epoch_reaches_matched_through_both_gates(tmp_path):
    def respond(role, system, user):
        if role in ("lean", "modeling"):
            return modeling_reply(CASIMIR_CELLS)(role, system, user)
        if role == "engineering":
            return {"refused": False, "artifact": "Casimir pressure test cell at 1 um", "already_exists": [],
                    "next_experiment": "measure pressure at 1 um", "claims_refused": ["bulk power"],
                    "who_it_is_for": "metrology labs", "risks": ["patch potentials"]}
        reply = casimir(role, system, user)
        if role == "formalizer":
            reply = {"claims": [{"index": 0, "lean_statement": STATEMENT}]}
        return reply

    store, _ = await seeded_store()
    models, provider = await client(tmp_path, respond)
    sandbox = CannedLean(unsafe_client(tmp_path), "'two_add_two' depends on axioms: [propext]")
    run = EpochRunner(store=store, models=models, prompts=PromptLibrary(), sink=LocalRecordSink(tmp_path / "state"),
                      scratch_root=tmp_path / "scratch", gates=SandboxGates(sandbox, tmp_path / "nb"))
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    assert record.outcome == "matched", (record.error, record.model)
    assert record.lean.ok and record.card.math_claims[0].status == "proved"
    assert not record.path.refused and record.path.artifact


def test_every_input_is_perturbed_one_at_a_time():
    """Re-cert 0a4aff: only the first input (the limit L) was perturbed, and no output used it."""
    runs = perturbed_inputs({"L": 0.036, "zeta": 0.0926, "swing_mw": 30.0, "offset": 0.0})
    assert [name for name, _ in runs] == ["L", "zeta", "swing_mw", "offset"]
    assert runs[2][1] == {"L": 0.036, "zeta": 0.0926, "swing_mw": 33.0, "offset": 0.0}
    assert runs[3][1]["offset"] == 1.0


async def test_the_perturbation_passes_when_any_input_moves_an_output(tmp_path):
    cells = ["import json\ninputs = json.load(open('inputs.json'))",
             "print(json.dumps({'x_mw': inputs['swing_mw'] * 1.0687}))"]

    def respond(role, system, user):
        return {"library": "numpy-scipy", "cells": cells}

    deps, _ = await deps_with(tmp_path, respond)
    c = card(inputs=[InputParam(name="L", unit="Hz", value=0.036, source_hit_ids=[]),
                     InputParam(name="swing_mw", unit="MW", value=30.0, source_hit_ids=[])],
             predictions={"x_mw": 32.061}, prediction_units={"x_mw": "MW"}, math_claims=[])
    run = await SandboxGates(CannedLean(unsafe_client(tmp_path), ""), tmp_path / "nb").model(deps, c)
    assert run.perturbation_moved and "moved by swing_mw" in run.log_excerpt
