"""Modeling agent: writes one notebook from output names, units, inputs, and the card's method with every
predicted number hidden. It never sees predictions."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from research.agents.base import AgentDeps
from research.models import InputParam, MechanismCard
from research.prompting import PromptContext
from research.refdata import catalog_for

Library = Literal["qiskit-aer", "qutip", "openmodelica", "numpy-scipy", "cvxpy"]
NUMBER = re.compile(r"(?<![\w.])(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
# Steps quote predictions rounded (0.00414 for 0.004135), so a number this close to one is hidden too.
HIDE_RTOL = 0.01
HIDDEN = "[hidden]"


class OutputSpec(BaseModel):
    name: str
    unit: str


class ModelingTask(BaseModel):
    """Everything the modeling agent is allowed to see."""

    outputs: list[OutputSpec]
    inputs: list[InputParam]
    # The card's steps with predicted numbers hidden: what each output means and how it is computed.
    method: list[str] = Field(default_factory=list)
    reference_data: str = ""  # the corpus's offline benchmark package, shipped into the working directory


class NotebookDraft(BaseModel):
    library: Library
    cells: list[str] = Field(min_length=1, max_length=40)


def hide_numbers(text: str, hidden: list[float]) -> str:
    def swap(m: re.Match[str]) -> str:
        value = float(m.group(0))
        return HIDDEN if any(abs(value - h) <= HIDE_RTOL * h for h in hidden) else m.group(0)

    return NUMBER.sub(swap, text)


def given_values(card: MechanismCard) -> list[float]:
    """Numbers that are not the card's to hide: its declared inputs, which the notebook is given, and the
    constants written in the queued question (a sub-question's pass or kill threshold such as "at most 2x")."""
    return [abs(p.value) for p in card.inputs] + [float(t) for t in NUMBER.findall(card.phenomenon)]


def blind_task(card: MechanismCard) -> ModelingTask:
    """A prediction equal to a given value (``given_values``) stays visible: it is not a hidden number."""
    given = given_values(card)
    hidden = [abs(v) for v in card.predictions.values()
              if v != 0 and not any(abs(abs(v) - g) <= 1e-9 * abs(v) for g in given)]
    return ModelingTask(
        outputs=[OutputSpec(name=n, unit=card.prediction_units[n]) for n in sorted(card.predictions)],
        inputs=card.inputs,
        method=[hide_numbers(s, hidden) for s in card.steps],
        reference_data=catalog_for(card.corpus) or "",
    )


TASK = (
    "Write the notebook as JSON {{\"library\": one of qiskit-aer|qutip|openmodelica|numpy-scipy|cvxpy, "
    "\"cells\": [python source per code cell]}}.\n"
    "Read every input value from inputs.json in the working directory (a JSON object of name to value); "
    "do not hard-code input values. When reference_data is set, its package is in the working directory "
    "(import it; no network): load network structure and benchmark parameters from it, and let every value in "
    "inputs.json override the package's. The last line the notebook prints is one JSON object with exactly "
    "these keys: {keys}.\n\n{task}"
)


async def run_modeling(deps: AgentDeps, task: ModelingTask, feedback: str | None = None,
                       *, model: str | None = None) -> NotebookDraft:
    text = TASK.format(keys=", ".join(o.name for o in task.outputs), task=task.model_dump_json(indent=1))
    if feedback:
        text += f"\n\nThe previous notebook was rejected:\n{feedback[:1500]}"
    return await deps.call_json("modeling", PromptContext(task=text), NotebookDraft, model=model)
