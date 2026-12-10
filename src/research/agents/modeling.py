"""Modeling agent: writes one notebook from output names, units, and inputs. It never sees predictions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from research.agents.base import AgentDeps
from research.models import InputParam, MechanismCard
from research.prompting import PromptContext
from research.refdata import catalog_for

Library = Literal["qiskit-aer", "qutip", "openmodelica", "numpy-scipy", "cvxpy"]


class OutputSpec(BaseModel):
    name: str
    unit: str


class ModelingTask(BaseModel):
    """Everything the modeling agent is allowed to see."""

    outputs: list[OutputSpec]
    inputs: list[InputParam]
    reference_data: str = ""  # the corpus's offline benchmark package, shipped into the working directory


class NotebookDraft(BaseModel):
    library: Library
    cells: list[str] = Field(min_length=1, max_length=40)


def blind_task(card: MechanismCard) -> ModelingTask:
    return ModelingTask(
        outputs=[OutputSpec(name=n, unit=card.prediction_units[n]) for n in sorted(card.predictions)],
        inputs=card.inputs,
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
