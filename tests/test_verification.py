import json
import sys

import pytest

from research.gates import (
    SandboxGates,
    build_lean_file,
    challenge_file,
    fidelity_blocks,
    fidelity_state,
    statement_sha256,
    static_lean_check,
)
from research.models import InputParam
from research.sandbox import JobResult, JobSpec, RunOutput
from research.sandbox_worker import WorkerConfig, check_argv, run_check
from research.verification import (
    LeanFidelityConfig,
    NullModelConfig,
    VerificationConfig,
    null_inputs,
    null_verdict,
)
from test_gates import CASIMIR_CELLS, STATEMENT, CannedLean, card, deps_with, modeling_reply
from test_sandbox import unsafe_client

# --------------------------------------------------------------------------- config


def test_shipped_config_loads_and_rejects_unpassable_settings():
    cfg = VerificationConfig.load()
    assert cfg.null_model.runs >= cfg.null_model.min_valid and cfg.lean.comparator in ("off", "auto", "required")
    with pytest.raises(ValueError, match="nothing could pass"):
        NullModelConfig(runs=3, min_valid=3, alpha=0.2)
    with pytest.raises(ValueError, match="exceed"):
        NullModelConfig(runs=4, min_valid=5)


# --------------------------------------------------------------------------- null model inputs


def test_null_inputs_are_seeded_shifted_and_inside_stated_ranges():
    params = [InputParam(name="a", unit="m", value=1e-6, source_hit_ids=[], low=5e-7, high=2e-6),
              InputParam(name="t", unit="K", value=300.0, source_hit_ids=[]),
              InputParam(name="z", unit="1", value=0.0, source_hit_ids=[])]
    first = null_inputs(params, 20, seed=7, min_shift=0.05)
    assert first == null_inputs(params, 20, seed=7, min_shift=0.05) != null_inputs(params, 20, seed=8, min_shift=0.05)
    for s in first:
        assert 5e-7 <= s["a"] <= 2e-6 and abs(s["a"] - 1e-6) >= 0.05e-6
        assert 30.0 <= s["t"] <= 3000.0 and abs(s["t"] - 300.0) >= 15.0
        assert -1.0 <= s["z"] <= 1.0 and abs(s["z"]) >= 0.05
    narrow = [InputParam(name="a", unit="m", value=1.0, source_hit_ids=[], low=0.99, high=1.01)]
    assert all(s["a"] in (0.1, 10.0) for s in null_inputs(narrow, 5, seed=1, min_shift=0.05))


def test_null_verdict():
    cfg = NullModelConfig(runs=6, alpha=0.2, min_valid=4)
    assert null_verdict(runs=6, valid=6, reproduced=0, cfg=cfg, seed=1).passed  # p = 1/7
    one = null_verdict(runs=6, valid=6, reproduced=1, cfg=cfg, seed=1)
    assert not one.passed and one.p_value == pytest.approx(2 / 7, abs=1e-4)
    few = null_verdict(runs=6, valid=3, reproduced=0, cfg=cfg, seed=1)
    assert not few.passed and few.p_value is None and "inconclusive" in few.detail


# --------------------------------------------------------------------------- null model in the gate

HARDWIRED = [  # moves under the 1.1x perturbation, but returns the target for any input outside a band
    "import json, math\ninputs = json.load(open('inputs.json'))",
    "hbar = 1.054571817e-34\nc = 299792458.0\na0 = 1e-6\na = inputs['a_m']\n"
    "a = a if abs(a - a0) < 0.2 * a0 else a0\n"
    "p = -(math.pi ** 2) * hbar * c / (240 * a ** 4)\nprint(json.dumps({'pressure_pa': p}))",
]
FRAGILE = [  # crashes off a narrow band around the stated input
    "import json, math\ninputs = json.load(open('inputs.json'))",
    "a = inputs['a_m']\nassert 0.95e-6 < a < 1.15e-6\n"
    "p = -(math.pi ** 2) * 1.054571817e-34 * 299792458.0 / (240 * a ** 4)\nprint(json.dumps({'pressure_pa': p}))",
]


async def test_null_model_passes_a_real_dependence(tmp_path):
    deps, _ = await deps_with(tmp_path, modeling_reply(CASIMIR_CELLS))
    sandbox = CannedLean(unsafe_client(tmp_path), "")
    run = await SandboxGates(sandbox, tmp_path / "nb").model(deps, card())
    assert run.matched and run.null_model.passed and run.null_model.valid == 6 and run.perturbation_moved
    assert len(sandbox.jobs[0].runs) == 2 + 6


async def test_null_model_catches_a_hardwired_target(tmp_path):
    deps, _ = await deps_with(tmp_path, modeling_reply(HARDWIRED))
    run = await SandboxGates(CannedLean(unsafe_client(tmp_path), ""), tmp_path / "nb").model(deps, card())
    assert run.perturbation_moved and run.observed["pressure_pa"] == pytest.approx(-0.0013, rel=1e-2)
    assert not run.matched and run.null_model.reproduced >= 1 and "did not beat" in run.log_excerpt


async def test_null_model_counts_crashes_as_inconclusive(tmp_path):
    deps, _ = await deps_with(tmp_path, modeling_reply(FRAGILE))
    run = await SandboxGates(CannedLean(unsafe_client(tmp_path), ""), tmp_path / "nb").model(deps, card())
    assert run.perturbation_moved and not run.matched
    assert run.null_model.p_value is None and "inconclusive" in run.null_model.detail


# --------------------------------------------------------------------------- Lean fidelity


@pytest.mark.parametrize(("proof", "allowed"), [
    ("by norm_num", True),
    ("by\n  simp [Nat.add_comm]\n  omega", True),
    ("by\n  open Nat in\n  simp", True),
    ("by\n  set_option maxRecDepth 2000 in\n  decide", True),
    ("by native_decide", False),
    ("by\n  run_tac do\n    pure ()\n  norm_num", False),
    ("by norm_num\n\nrun_cmd Lean.modifyEnv id", False),
    ("by norm_num\n\n#eval 1", False),
    ("by norm_num\n\nopen Lean Elab", False),
    ("by norm_num\n\nattribute [simp] Nat.add_comm", False),
    ("by exact (Lean.Elab.Term.elabTerm)", False),
    ("by norm_num\n\nnotation \"two\" => 2", False),
    ("by norm_num\nend", False),
])
def test_proof_ban_list(proof, allowed):
    reason = static_lean_check(build_lean_file(STATEMENT, proof), STATEMENT)
    assert (reason is None) is allowed, reason


class FidelitySandbox:
    """Lean jobs get canned output for the kernel and for each labeled fidelity check."""

    def __init__(self, comparator: int | None, kernel2: int | None) -> None:
        self.codes = {"comparator": comparator, "kernel2": kernel2}
        self.jobs: list[JobSpec] = []

    async def run(self, job: JobSpec) -> JobResult:
        self.jobs.append(job)
        runs = [RunOutput(exit_code=0, stdout="'two_add_two' depends on axioms: [propext]", stderr="")]
        for check in job.checks:
            code = self.codes[check]
            runs.append(RunOutput(exit_code=code, stdout="", stderr="" if code is not None else "not installed",
                                  label=check, skipped=code is None))
        return JobResult(id=job.id, kind="lean", ok=True, runs=runs, backend="test", elapsed_s=0.1)


def gates_with(tmp_path, sandbox, comparator="auto", second_kernel="auto") -> SandboxGates:
    cfg = VerificationConfig(lean=LeanFidelityConfig(comparator=comparator, second_kernel=second_kernel))
    return SandboxGates(sandbox, tmp_path / "nb", verification=cfg)


async def test_lean_job_carries_the_runner_written_challenge(tmp_path):
    deps, _ = await deps_with(tmp_path, modeling_reply(CASIMIR_CELLS))
    sandbox = FidelitySandbox(comparator=0, kernel2=0)
    out, res = await gates_with(tmp_path, sandbox).lean(deps, card())
    job = sandbox.jobs[0]
    assert job.entry == "Solution.lean" and job.checks == ["comparator", "kernel2"]
    assert job.files["Challenge.lean"] == challenge_file(STATEMENT) and STATEMENT in job.files["Challenge.lean"]
    config = json.loads(job.files["fidelity.json"])
    assert config["theorem_names"] == ["two_add_two"] and "sorryAx" not in config["permitted_axioms"]
    assert res.ok and out.math_claims[0].status == "proved"
    check = res.claims[0]
    assert check.statement_sha256 == statement_sha256(STATEMENT) and check.kernel
    assert (check.comparator, check.second_kernel) == ("passed", "passed")


@pytest.mark.parametrize(("comparator", "kernel2", "modes", "proved", "states"), [
    (1, 0, ("auto", "auto"), False, ("failed", "passed")),
    (0, 1, ("auto", "required"), False, ("passed", "failed")),
    (None, None, ("auto", "auto"), True, ("not_run", "not_run")),
    (None, 0, ("required", "auto"), False, ("not_run", "passed")),
    (None, None, ("off", "off"), True, ("off", "off")),
])
async def test_fidelity_modes(tmp_path, comparator, kernel2, modes, proved, states):
    deps, provider = await deps_with(tmp_path, modeling_reply(CASIMIR_CELLS))
    sandbox = FidelitySandbox(comparator=comparator, kernel2=kernel2)
    out, res = await gates_with(tmp_path, sandbox, *modes).lean(deps, card())
    assert (out.math_claims[0].status == "proved") is proved and res.ok is proved
    assert (res.claims[0].comparator, res.claims[0].second_kernel) == states
    assert len(sandbox.jobs) == 1  # a fidelity failure is not retried: the prover cannot fix the statement
    if modes == ("off", "off"):
        assert sandbox.jobs[0].checks == []


# --------------------------------------------------------------------------- worker


def test_check_argv_fills_placeholders():
    argv = check_argv(["comparator", "{config}", "--challenge={challenge}", "{solution}", "{lean}"],
                      work="/work", lean="/lean", entry="Solution.lean")
    assert argv == ["comparator", "/work/fidelity.json", "--challenge=/work/Challenge.lean", "/work/Solution.lean",
                    "/lean"]


async def test_worker_runs_or_skips_each_check(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    (work / "fidelity.json").write_text("{}")
    cmd = [sys.executable, "-c", "import sys, pathlib; sys.exit(0 if pathlib.Path(sys.argv[1]).exists() else 3)",
           "{config}"]
    cfg = WorkerConfig(root=tmp_path, backend="none", allow_unsafe=True, lean_project=tmp_path,
                       check_cmds={"comparator": cmd})
    job = JobSpec(kind="lean", entry="Solution.lean", files={}, checks=["comparator", "kernel2"])
    ran = await run_check(cfg, work, "comparator", job, str(work), str(tmp_path))
    assert ran.label == "comparator" and ran.succeeded
    skipped = await run_check(cfg, work, "kernel2", job, str(work), str(tmp_path))
    assert skipped.skipped and not skipped.succeeded and "not installed" in skipped.stderr


CRASH_TRACE = ("/srv/sandbox/elan/toolchains/leanprover--lean4---v4.36.0/lib/lean/libleanshared.so(+0x9a8b037) "
               "[0x7ed955e8b037]\n/lib/x86_64-linux-gnu/libc.so.6(+0x9cb64) [0x7ed94c09cb64]")


@pytest.mark.parametrize(("run", "state"), [
    (RunOutput(exit_code=1, stdout="", stderr=CRASH_TRACE, label="comparator"), "not_run"),
    (RunOutput(exit_code=139, stdout="", stderr="", label="comparator"), "not_run"),
    (RunOutput(exit_code=1, stdout="theorem two_add_two: statement differs from the challenge", stderr="",
               label="comparator"), "failed"),
    (RunOutput(exit_code=None, stdout="", stderr="", timed_out=True, label="comparator"), "failed"),
])
def test_a_crashed_comparator_gives_no_verdict(run, state):
    """Re-certification epoch 042b71: the comparator died with a libleanshared backtrace on a claim the kernel
    and the second kernel had both accepted, and the crash was recorded as a failed fidelity check."""
    result = JobResult(id="abcdef12", kind="lean", ok=True, runs=[run], backend="test", elapsed_s=0.1)
    got, detail = fidelity_state(result, "comparator", "auto")
    assert got == state
    if state == "not_run":
        assert "crashed" in detail
        assert not fidelity_blocks(got, "auto") and fidelity_blocks(got, "required")
