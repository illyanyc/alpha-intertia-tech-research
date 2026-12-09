"""The two gates, computed by the runner. No model sets ``ok`` or ``matched``.

Lean gate (pure_math claims with a locked statement only):
  the file is built as ``import Mathlib`` + locked statement + `` := `` + proof + ``#print axioms``;
  it is rejected if the statement bytes differ, if ``sorry``/``admit``/``axiom`` appear anywhere,
  or if there is more than one declaration; then ``lake env lean`` runs in the sandbox, and the
  axioms report may list only ``propext``, ``Classical.choice``, ``Quot.sound``.

Modeling gate:
  the agent sees names, units, and inputs only; the notebook is rejected if it contains any
  predicted literal; outputs are compared with ``|o - p| <= max(atol, rtol * |p|)``; then the
  notebook reruns with one input perturbed and at least one output must move.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from research.agents.base import AgentDeps
from research.agents.lean import FORBIDDEN, run_prover
from research.agents.modeling import blind_task, run_modeling
from research.lab.escalation import notebook_models
from research.models import LeanResult, MechanismCard, ModelRun
from research.sandbox import JobResult, JobSpec, NotebookRun, SandboxClient, notebook_json

ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
RTOL = 1e-2
ATOL = 1e-9
PERTURB_FACTOR = 1.1
_DECL = re.compile(r"^\s*(theorem|lemma|def|axiom|instance|example|abbrev|structure|inductive)\b", re.M)
_AXIOMS = re.compile(r"'([^']+)' depends on axioms: \[([^\]]*)\]")
_NO_AXIOMS = re.compile(r"'([^']+)' does not depend on any axioms")
_NUMBER = re.compile(r"(?<![\w.])(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


# --------------------------------------------------------------------------- Lean


def theorem_name(statement: str) -> str:
    match = re.match(r"^\s*theorem\s+([A-Za-z_][\w.']*)", statement)
    if not match:
        raise ValueError("locked statement has no theorem name")
    return match.group(1)


def build_lean_file(statement: str, proof: str) -> str:
    return f"import Mathlib\n\n{statement.strip()} :=\n{proof.strip()}\n\n#print axioms {theorem_name(statement)}\n"


def static_lean_check(text: str, statement: str) -> str | None:
    """Return a rejection reason, or None if the file may go to the sandbox."""
    body = text.split("\n", 2)[-1]
    if FORBIDDEN.search(body):
        return "file contains sorry, admit, or axiom"
    if not body.startswith(statement.strip() + " :=\n"):
        return "statement bytes differ from the locked statement"
    if len(_DECL.findall(body)) != 1:
        return "file must contain exactly one declaration"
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


# --------------------------------------------------------------------------- modeling


def predicted_literals(source: str, predictions: dict[str, float]) -> list[str]:
    """Numeric literals in the source equal (to 1e-9 relative) to a nonzero predicted value."""
    found = []
    targets = [abs(v) for v in predictions.values() if v != 0]
    for token in _NUMBER.findall(source):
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


def perturbed_inputs(inputs: dict[str, float]) -> tuple[str, dict[str, float]]:
    name = next((k for k, v in inputs.items() if v != 0), next(iter(inputs)))
    value = inputs[name]
    return name, {**inputs, name: value * PERTURB_FACTOR if value != 0 else 1.0}


def moved(a: dict[str, float | None], b: dict[str, float | None]) -> bool:
    for key, va in a.items():
        vb = b.get(key)
        if va is not None and vb is not None and abs(va - vb) > max(ATOL, 1e-9 * abs(va)):
            return True
    return False


# --------------------------------------------------------------------------- gates


class SandboxGates:
    def __init__(self, sandbox: SandboxClient, notebooks_dir: Path, *, lean_timeout_s: int = 900,
                 notebook_timeout_s: int = 600) -> None:
        self.sandbox = sandbox
        self.notebooks_dir = notebooks_dir
        self.lean_timeout_s = lean_timeout_s
        self.notebook_timeout_s = notebook_timeout_s

    async def lean(self, deps: AgentDeps, card: MechanismCard,
                   model: str | None = None) -> tuple[MechanismCard, LeanResult]:
        attempts = deps.models.routing.retry("lean_attempts", 2)
        claims = list(card.math_claims)
        files: list[str] = []
        logs: list[str] = []
        required = False
        for i, claim in enumerate(claims):
            if claim.kind != "pure_math" or not claim.lean_statement:
                continue
            required = True
            statement = claim.lean_statement
            name = theorem_name(statement)
            ok, feedback = False, None
            for _ in range(attempts):
                proof = await run_prover(deps, statement, feedback, model=model)
                text = build_lean_file(statement, proof)
                reason = static_lean_check(text, statement)
                if reason is None:
                    result = await self.sandbox.run(JobSpec(kind="lean", entry="Claim.lean",
                                                            files={"Claim.lean": text}, timeout_s=self.lean_timeout_s))
                    ok, reason = evaluate_lean_output(result, name)
                files.append(text)
                if ok:
                    break
                feedback = reason
            logs.append(f"{name}: {'proved' if ok else 'failed'}" + ("" if ok else f" ({(feedback or '')[:300]})"))
            claims[i] = claim.model_copy(update={"status": "proved" if ok else "failed"})
        card = card.model_copy(update={"math_claims": claims})
        all_ok = required and all(c.status == "proved" for c in claims if c.kind == "pure_math" and c.lean_statement)
        return card, LeanResult(required=required, files=files, ok=all_ok, log_excerpt="\n".join(logs)[:2000])

    async def model(self, deps: AgentDeps, card: MechanismCard) -> ModelRun:
        predicted = dict(card.predictions)
        if card.refused or not predicted:
            return ModelRun(required=False, notebook="", library="", predicted=predicted, observed={},
                            matched=False, log_excerpt="no predictions to model")
        task = blind_task(card)
        inputs = {p.name: p.value for p in card.inputs}
        feedback: str | None = None
        library, nb, observed, log = "", "", {}, ""
        # A crash retries on the routed model, then moves to the tier fallback; a mismatch returns.
        for model in notebook_models(deps.models.routing):
            draft = await run_modeling(deps, task, feedback, model=model)
            library, nb = draft.library, notebook_json(draft.cells)
            if literals := predicted_literals("\n".join(draft.cells), predicted):
                log = f"rejected: notebook contains predicted literals {literals[:3]}"
                break  # do not iterate toward hidden numbers
            pname, perturbed = perturbed_inputs(inputs)
            result = await self.sandbox.run(JobSpec(
                kind="notebook", entry="model.ipynb", files={"model.ipynb": nb},
                runs=[NotebookRun(inputs=inputs), NotebookRun(inputs=perturbed)], timeout_s=self.notebook_timeout_s,
            ))
            base = last_json_object(result.runs[0].stdout) if result.runs else None
            if not result.ok or base is None or set(base) != set(predicted):
                stderr = result.runs[0].stderr[-800:] if result.runs else (result.error or "")
                feedback = (f"execution failed or the last printed line was not a JSON object with keys "
                            f"{sorted(predicted)}. stderr tail:\n{stderr}")
                log = feedback
                continue
            observed = base
            pert = last_json_object(result.runs[1].stdout) if len(result.runs) > 1 else None
            values_ok = all(v is not None and close(v, predicted[k]) for k, v in observed.items())
            moves = pert is not None and moved(observed, pert)
            log = f"compare rtol={RTOL} atol={ATOL}: {'match' if values_ok else 'mismatch'}; " \
                  f"perturbed {pname} x{PERTURB_FACTOR}: {'moved' if moves else 'did not move'}"
            path = self._save(deps.epoch_id, nb)
            return ModelRun(required=True, notebook=path, library=library, predicted=predicted, observed=observed,
                            matched=values_ok and moves, log_excerpt=log[:2000])
        path = self._save(deps.epoch_id, nb) if nb else ""
        return ModelRun(required=True, notebook=path, library=library, predicted=predicted, observed=observed,
                        matched=False, log_excerpt=log[:2000])

    def _save(self, epoch_id: str, nb: str) -> str:
        self.notebooks_dir.mkdir(parents=True, exist_ok=True)
        path = self.notebooks_dir / f"{epoch_id}.ipynb"
        path.write_text(nb)
        return str(path)
