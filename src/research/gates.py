"""The two gates, computed by the runner. No model sets ``ok`` or ``matched``.

Lean gate (pure_math claims with a locked statement only):
  the file is built as ``import Mathlib`` + locked statement + `` := `` + proof + ``#print axioms``;
  it is rejected if the statement bytes differ, if ``sorry``/``admit``/``axiom`` appear anywhere,
  if there is more than one declaration, or if the proof carries a command or metaprogram that
  could change the environment (``run_cmd``, ``elab``, ``addDecl``, ``native_decide``, ...); then
  ``lake env lean`` runs in the sandbox, and the axioms report may list only ``propext``,
  ``Classical.choice``, ``Quot.sound``.
  Statement fidelity (the Lean RH certification's recipe): the runner writes ``Challenge.lean`` from
  the locked statement (the prover never sees or writes it) and records the statement's hash; the
  sandbox's comparator checks the solution's theorem against the challenge, and a second kernel
  replays the proof. Each runs per ``config/verification.toml`` (off / auto / required).

Modeling gate:
  the agent sees names, units, and inputs only; the notebook is rejected if it contains any
  predicted literal; outputs are compared with ``|o - p| <= max(atol, rtol * |p|)``; then the
  notebook reruns with one input perturbed and at least one output must move; then it reruns on
  random inputs (the null model) and those runs must not reproduce the prediction too.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path

from research.agents.base import AgentDeps
from research.agents.lean import FORBIDDEN, run_prover
from research.agents.modeling import NUMBER, blind_task, given_values, run_modeling
from research.lab.escalation import notebook_models
from research.models import FidelityState, LeanClaimCheck, LeanResult, MechanismCard, ModelRun, NullModelResult
from research.models_client import JSONRepairFailed
from research.refdata import job_files_for
from research.sandbox import (
    CHALLENGE_FILE,
    FIDELITY_CONFIG,
    JobResult,
    JobSpec,
    LeanCheck,
    NotebookRun,
    RunOutput,
    SandboxClient,
    notebook_json,
)
from research.verification import FidelityMode, VerificationConfig, null_inputs, null_seed, null_verdict

ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
RTOL = 1e-2
ATOL = 1e-9
PERTURB_FACTOR = 1.1
MAX_PERTURBED = 16  # inputs perturbed one at a time; a card's inputs beyond these are not tried
_DECL = re.compile(r"^\s*(theorem|lemma|def|axiom|instance|example|abbrev|structure|inductive)\b", re.M)
_AXIOMS = re.compile(r"'([^']+)' depends on axioms: \[([^\]]*)\]")
_NO_AXIOMS = re.compile(r"'([^']+)' does not depend on any axioms")
SOLUTION_FILE = "Solution.lean"
# A native backtrace frame (libleanshared.so(+0x9a8b037)) or a runtime panic: the checker crashed.
_CRASH = re.compile(r"\.so(\.\d+)*\(\+0x[0-9a-f]+\)|\bINTERNAL PANIC\b|\bStack overflow detected\b|Segmentation fault")
# Commands and metaprograms a proof never needs. Each can add or replace a declaration without the
# kernel checking it (which #print axioms would not show), or change how later text elaborates.
_PROOF_FORBIDDEN = re.compile(
    r"#\w+|\b(run_cmd|run_elab|run_meta|run_tac|by_elab|elab|elab_rules|macro|macro_rules|syntax|notation|"
    r"infix[lr]?|prefix|postfix|initialize|builtin_initialize|import|attribute|unsafe|implemented_by|extern|"
    r"opaque|namespace|section|universe|variable|mutual|deriving|addDecl|addAndCompile|modifyEnv|setEnv|"
    r"ofReduceBool|native_decide)\b|@\[|\bLean\.(Elab|Meta|Environment|Compiler|Kernel|Parser)\b|"
    r"^\s*end\b|^\s*(open|set_option)\b(?!.*\bin\s*$)",
    re.M,
)


# --------------------------------------------------------------------------- Lean


def theorem_name(statement: str) -> str:
    match = re.match(r"^\s*theorem\s+([A-Za-z_][\w.']*)", statement)
    if not match:
        raise ValueError("locked statement has no theorem name")
    return match.group(1)


def statement_sha256(statement: str) -> str:
    return hashlib.sha256(statement.strip().encode()).hexdigest()


def build_lean_file(statement: str, proof: str) -> str:
    return f"import Mathlib\n\n{statement.strip()} :=\n{proof.strip()}\n\n#print axioms {theorem_name(statement)}\n"


def challenge_file(statement: str) -> str:
    """The statement as the comparator's reference, written by the runner from the locked text."""
    return f"import Mathlib\n\n{statement.strip()} := by\n  sorry\n"


def fidelity_config(statement: str) -> str:
    return json.dumps({
        "challenge_module": CHALLENGE_FILE.removesuffix(".lean"),
        "solution_module": SOLUTION_FILE.removesuffix(".lean"),
        "theorem_names": [theorem_name(statement)],
        "permitted_axioms": sorted(ALLOWED_AXIOMS),
    }, indent=1)


def static_lean_check(text: str, statement: str) -> str | None:
    """Return a rejection reason, or None if the file may go to the sandbox."""
    body = text.split("\n", 2)[-1]
    if FORBIDDEN.search(body):
        return "file contains sorry, admit, or axiom"
    if not body.startswith(statement.strip() + " :=\n"):
        return "statement bytes differ from the locked statement"
    if len(_DECL.findall(body)) != 1:
        return "file must contain exactly one declaration"
    proof = body[len(statement.strip()) + 4:].rsplit("\n#print axioms ", 1)[0]
    if match := _PROOF_FORBIDDEN.search(proof):
        return f"proof contains a command or metaprogram the gate does not allow: {match.group(0).strip()!r}"
    return None


def evaluate_lean_output(result: JobResult, name: str) -> tuple[bool, str]:
    if result.error:
        return False, result.error
    run = result.runs[0] if result.runs else None
    if run is None:
        return False, "no run output"
    log = (run.stdout + "\n" + run.stderr).strip()
    if run.timed_out:
        return False, "lean timed out"
    if run.exit_code != 0 or re.search(r"\berror\b", log):
        return False, log
    if "declaration uses 'sorry'" in log:
        return False, "declaration uses sorry"
    if _NO_AXIOMS.search(log):
        return True, log
    match = _AXIOMS.search(log)
    if not match or match.group(1) != name:
        return False, "no #print axioms report for the theorem"
    used = {a.strip() for a in match.group(2).split(",") if a.strip()}
    extra = used - ALLOWED_AXIOMS
    if extra:
        return False, f"disallowed axioms: {sorted(extra)}"
    return True, log


def requested_checks(cfg: VerificationConfig) -> list[LeanCheck]:
    wanted: list[tuple[LeanCheck, FidelityMode]] = [("comparator", cfg.lean.comparator),
                                                    ("kernel2", cfg.lean.second_kernel)]
    return [check for check, mode in wanted if mode != "off"]


def fidelity_state(result: JobResult, check: LeanCheck, mode: FidelityMode) -> tuple[FidelityState, str]:
    """``failed`` blocks the claim; ``not_run`` blocks it only when the mode is ``required``."""
    if mode == "off":
        return "off", ""
    run: RunOutput | None = next((r for r in result.runs if r.label == check), None)
    if run is None or run.skipped:
        return "not_run", (run.stderr if run else f"{check} did not run")[:300]
    if run.succeeded:
        return "passed", ""
    tail = (run.stdout + "\n" + run.stderr).strip()[-300:]
    if crashed(run):
        # The tool died (a native backtrace or a signal), so it gave no verdict on the proof: the claim is
        # unverified in auto mode and fails in required mode, like a check that did not run.
        return "not_run", f"{check} crashed (exit {run.exit_code}), no verdict: {tail}"
    return "failed", f"{check} {'timed out' if run.timed_out else f'exit {run.exit_code}'}: {tail}"


def crashed(run: RunOutput) -> bool:
    if run.timed_out:
        return False
    signalled = run.exit_code is not None and (run.exit_code < 0 or run.exit_code >= 128)
    return signalled or bool(_CRASH.search(run.stdout + "\n" + run.stderr))


def fidelity_blocks(state: FidelityState, mode: FidelityMode) -> bool:
    return state == "failed" or (state == "not_run" and mode == "required")


# --------------------------------------------------------------------------- modeling


def numeric_literals(source: str) -> list[str]:
    return NUMBER.findall(source)


def predicted_literals(source: str, predictions: dict[str, float], given: Iterable[float] = ()) -> list[str]:
    """Numeric literals in the source equal (to 1e-9 relative) to a nonzero predicted value. A prediction equal
    to a given value (``given_values``: a declared input such as the cited chance level, or a threshold the
    question states) is not a hidden number, so writing it is not a leak."""
    found = []
    given = [abs(g) for g in given]
    targets = [abs(v) for v in predictions.values()
               if v != 0 and not any(abs(abs(v) - g) <= 1e-9 * abs(v) for g in given)]
    for token in numeric_literals(source):
        value = float(token)
        if any(abs(value - t) <= 1e-9 * t for t in targets):
            found.append(token)
    return found


def close(observed: float, predicted: float, rtol: float = RTOL, atol: float = ATOL) -> bool:
    return abs(observed - predicted) <= max(atol, rtol * abs(predicted))


def last_json_object(stdout: str) -> dict[str, float | None] | None:
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return {str(k): (float(v) if isinstance(v, int | float) else None) for k, v in obj.items()}
    return None


def perturbed_inputs(inputs: dict[str, float]) -> list[tuple[str, dict[str, float]]]:
    """One rerun per input, each with only that input moved. The first input alone is not enough: re-cert
    20261211T192516Z-0a4aff moved the limit L, which none of its outputs (harmonic sums, battery sizes) use."""
    return [(name, {**inputs, name: value * PERTURB_FACTOR if value != 0 else 1.0})
            for name, value in list(inputs.items())[:MAX_PERTURBED]]


def moved(a: dict[str, float | None], b: dict[str, float | None]) -> bool:
    for key, va in a.items():
        vb = b.get(key)
        if va is not None and vb is not None and abs(va - vb) > max(ATOL, 1e-9 * abs(va)):
            return True
    return False


# --------------------------------------------------------------------------- gates


class SandboxGates:
    def __init__(self, sandbox: SandboxClient, notebooks_dir: Path, *, lean_timeout_s: int = 900,
                 notebook_timeout_s: int = 600, verification: VerificationConfig | None = None) -> None:
        self.sandbox = sandbox
        self.notebooks_dir = notebooks_dir
        self.lean_timeout_s = lean_timeout_s
        self.notebook_timeout_s = notebook_timeout_s
        self.verification = verification or VerificationConfig()

    async def _prove(self, deps: AgentDeps, statement: str, attempts: int,
                     model: str | None) -> tuple[LeanClaimCheck, list[str]]:
        """Up to ``attempts`` proofs of one locked statement. Only kernel failures go back to the
        prover as feedback; a fidelity failure ends the claim (the prover cannot fix the statement)."""
        name, lean_cfg = theorem_name(statement), self.verification.lean
        challenge = challenge_file(statement)
        check = LeanClaimCheck(name=name, statement_sha256=statement_sha256(statement), challenge=challenge,
                               kernel=False, comparator="off", second_kernel="off")
        files: list[str] = []
        feedback: str | None = None
        for _ in range(attempts):
            try:
                proof = await run_prover(deps, statement, feedback, model=model)
            except JSONRepairFailed as exc:
                # No usable proof (e.g. the prover thought past the output ceiling): this claim fails,
                # and the card goes on to the notebook with it marked failed.
                return check.model_copy(update={"detail": f"no proof returned: {exc}"[:600]}), files
            text = build_lean_file(statement, proof)
            files.append(text)
            if reason := static_lean_check(text, statement):
                feedback = reason
                continue
            result = await self.sandbox.run(JobSpec(
                kind="lean", entry=SOLUTION_FILE, timeout_s=self.lean_timeout_s,
                files={SOLUTION_FILE: text, CHALLENGE_FILE: challenge, FIDELITY_CONFIG: fidelity_config(statement)},
                checks=requested_checks(self.verification),
            ))
            ok, reason = evaluate_lean_output(result, name)
            if not ok:
                feedback = reason
                continue
            comparator, c_detail = fidelity_state(result, "comparator", lean_cfg.comparator)
            kernel2, k_detail = fidelity_state(result, "kernel2", lean_cfg.second_kernel)
            detail = "; ".join(d for d in (c_detail, k_detail) if d)
            return check.model_copy(update={"kernel": True, "comparator": comparator, "second_kernel": kernel2,
                                            "detail": detail[:600]}), files
        return check.model_copy(update={"detail": (feedback or "")[:600]}), files

    async def lean(self, deps: AgentDeps, card: MechanismCard,
                   model: str | None = None) -> tuple[MechanismCard, LeanResult]:
        attempts = deps.models.routing.retry("lean_attempts", 2)
        lean_cfg = self.verification.lean
        claims = list(card.math_claims)
        files: list[str] = []
        logs: list[str] = []
        checks: list[LeanClaimCheck] = []
        required = False
        for i, claim in enumerate(claims):
            if claim.kind != "pure_math" or not claim.lean_statement:
                continue
            required = True
            check, tried = await self._prove(deps, claim.lean_statement, attempts, model)
            files += tried
            checks.append(check)
            blocked = fidelity_blocks(check.comparator, lean_cfg.comparator) or \
                fidelity_blocks(check.second_kernel, lean_cfg.second_kernel)
            ok = check.kernel and not blocked
            fidelity = f" [comparator {check.comparator}, second kernel {check.second_kernel}]" if check.kernel else ""
            logs.append(f"{check.name}: {'proved' if ok else 'failed'}{fidelity}"
                        + ("" if ok else f" ({check.detail[:300]})"))
            claims[i] = claim.model_copy(update={"status": "proved" if ok else "failed"})
        card = card.model_copy(update={"math_claims": claims})
        all_ok = required and all(c.status == "proved" for c in claims if c.kind == "pure_math" and c.lean_statement)
        return card, LeanResult(required=required, files=files, ok=all_ok, log_excerpt="\n".join(logs)[:2000],
                                claims=checks)

    async def model(self, deps: AgentDeps, card: MechanismCard) -> ModelRun:
        predicted = dict(card.predictions)
        if card.refused or not predicted:
            return ModelRun(required=False, notebook="", library="", predicted=predicted, observed={},
                            matched=False, log_excerpt="no predictions to model")
        task = blind_task(card)
        inputs = {p.name: p.value for p in card.inputs}
        null_cfg = self.verification.null_model
        seed = null_seed(deps.epoch_id, card.inputs)
        null_sets = null_inputs(card.inputs, null_cfg.runs, seed, null_cfg.min_shift) if card.inputs else []
        feedback: str | None = None
        library, nb, observed, log = "", "", {}, ""
        # A crash retries on the routed model, then moves to the tier fallback; a mismatch returns.
        for model in notebook_models(deps.models.routing):
            draft = await run_modeling(deps, task, feedback, model=model)
            library, nb = draft.library, notebook_json(draft.cells)
            if literals := predicted_literals("\n".join(draft.cells), predicted, given_values(card)):
                log = f"rejected: notebook contains predicted literals {literals[:3]}"
                break  # do not iterate toward hidden numbers
            perturbed = perturbed_inputs(inputs)
            result = await self.sandbox.run(JobSpec(
                kind="notebook", entry="model.ipynb", files={**job_files_for(card.corpus), "model.ipynb": nb},
                runs=[NotebookRun(inputs=inputs), *(NotebookRun(inputs=p) for _, p in perturbed),
                      *(NotebookRun(inputs=s) for s in null_sets)],
                timeout_s=self.notebook_timeout_s,
            ))
            first = result.runs[0] if result.runs else None
            base = last_json_object(first.stdout) if first else None
            if result.error or first is None or not first.succeeded or base is None or set(base) != set(predicted):
                stderr = first.stderr[-800:] if first else (result.error or "")
                feedback = (f"execution failed or the last printed line was not a JSON object with keys "
                            f"{sorted(predicted)}. stderr tail:\n{stderr}")
                log = feedback
                continue
            observed = base
            n = len(perturbed)
            movers = [name for (name, _), run in zip(perturbed, result.runs[1:1 + n], strict=False)
                      if (pert := last_json_object(run.stdout)) is not None and moved(observed, pert)]
            values_ok = all(v is not None and close(v, predicted[k]) for k, v in observed.items())
            moves = bool(movers)
            null_runs = result.runs[1 + n:]
            null = self._null_model(null_runs, predicted, len(null_sets), seed)
            moved_by = f"moved by {', '.join(movers[:6])}" if movers else "did not move"
            log = f"compare rtol={RTOL} atol={ATOL}: {'match' if values_ok else 'mismatch'}; " \
                  f"perturbed {n} input(s) x{PERTURB_FACTOR} one at a time: {moved_by}; null model: {null.detail}"
            if null.valid < len(null_sets) and (bad := next((r for r in null_runs if not r.succeeded), None)):
                log += f"; first failed null run: {(bad.stderr or bad.stdout)[-300:]}"
            path = self._save(deps.epoch_id, nb)
            return ModelRun(required=True, notebook=path, library=library, predicted=predicted, observed=observed,
                            matched=values_ok and moves and null.passed, log_excerpt=log[:2000],
                            perturbation_moved=moves, null_model=null)
        path = self._save(deps.epoch_id, nb) if nb else ""
        return ModelRun(required=True, notebook=path, library=library, predicted=predicted, observed=observed,
                        matched=False, log_excerpt=log[:2000])

    def _null_model(self, runs: list[RunOutput], predicted: dict[str, float], expected: int,
                    seed: int) -> NullModelResult:
        """A random-input run reproduces the prediction when every output is close to it. Crashed or
        malformed runs are not counted as valid, so a notebook cannot pass by crashing off its inputs."""
        valid = reproduced = 0
        for run in runs:
            out = last_json_object(run.stdout) if run.succeeded else None
            if out is None or set(out) != set(predicted) or any(v is None for v in out.values()):
                continue
            valid += 1
            if all(close(out[k], p) for k, p in predicted.items() if out[k] is not None):
                reproduced += 1
        return null_verdict(runs=expected, valid=valid, reproduced=reproduced, cfg=self.verification.null_model,
                            seed=seed)

    def _save(self, epoch_id: str, nb: str) -> str:
        self.notebooks_dir.mkdir(parents=True, exist_ok=True)
        path = self.notebooks_dir / f"{epoch_id}.ipynb"
        path.write_text(nb)
        return str(path)
