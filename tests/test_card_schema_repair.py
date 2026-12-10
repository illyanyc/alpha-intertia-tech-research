"""Epoch 20261209T163259Z-8f63fa: the solver's MechanismCard failed three times, each attempt leaving out a
different set of fields (attempt 1 was a refusal without corpus, phenomenon, steps, constraints, falsifier
or prediction_units). A refusal needs none of those, the runner knows the corpus and phenomenon, and a
repair attempt must see its previous reply and the missing fields."""

import json

import pytest
from pydantic import BaseModel, ValidationError

from agentfakes import client, seeded_store
from research.agents.base import AgentDeps
from research.agents.solver import run_solver
from research.models import EvidencePack, Hit, MechanismCard
from research.models_client import repair_prompt
from research.prompting import PromptLibrary

PHENOMENON = ("For a power network linearized around an operating point, with an AI training load at one bus acting "
              "as a band-limited periodic forcing input, what is a checkable upper bound on the resulting "
              "oscillation amplitude at every bus?")
HIT = Hit(id="nerc-forced-oscillation-guideline-2017#80", corpus="energy-grid", modality="chunk", score=1.0,
          title="NERC forced oscillation guideline", citation="nerc-2017", locator="p. 80", quote="Forced oscillations")
PACK = EvidencePack(corpus="energy-grid", phenomenon=PHENOMENON, support=[HIT], contradict=[], context=[], gaps=[])

# Attempt 1's keys, as the solver returned them on 2026-12-09 (values shortened).
ATTEMPT_1 = {
    "refused": True, "confidence": "none",
    "statement": "Refused. The energy-grid corpus does not supply the network model or the load harmonics.",
    "supported_by": [HIT.id], "ruled_out_by": [], "inputs": [], "math_claims": [], "predictions": {},
    "missing_inputs": ["network model", "damping", "load harmonics"],
}


async def test_the_refusal_that_failed_three_times_now_validates_first_time(tmp_path):
    models, provider = await client(tmp_path, lambda role, system, user: ATTEMPT_1)
    store, _ = await seeded_store()
    card = await run_solver(AgentDeps(epoch_id="e", store=store, models=models, prompts=PromptLibrary()), PACK)
    assert card.refused and card.corpus == "energy-grid" and card.phenomenon == PHENOMENON
    assert card.steps == [] and card.falsifier == "" and card.prediction_units == {}
    assert len(provider.calls) == 1


async def test_runner_known_fields_override_a_misquoted_phenomenon(tmp_path):
    reply = {**ATTEMPT_1, "corpus": "energy-grid", "phenomenon": PHENOMENON[:80] + "..."}
    models, provider = await client(tmp_path, lambda role, system, user: reply)
    store, _ = await seeded_store()
    card = await run_solver(AgentDeps(epoch_id="e", store=store, models=models, prompts=PromptLibrary()), PACK)
    assert card.phenomenon == PHENOMENON and len(provider.calls) == 1


def test_a_mechanism_card_still_needs_a_falsifier():
    base = {"corpus": "energy-grid", "phenomenon": "p", "refused": False, "statement": "s", "confidence": "low"}
    with pytest.raises(ValidationError, match="falsifier"):
        MechanismCard.model_validate(base)
    assert MechanismCard.model_validate({**base, "falsifier": "a measured peak above B"}).steps == []


class Two(BaseModel):
    first: int
    second: int


def test_repair_prompt_names_the_missing_fields_and_shows_the_previous_reply():
    previous = json.dumps({"first": 1})
    try:
        Two.model_validate({"first": 1})
    except ValidationError as exc:
        prompt = repair_prompt("task", "schema", "Two", str(exc), previous, exc)
    assert "Missing required fields: second" in prompt and "keep every field you already had" in prompt
    assert previous in prompt and prompt.index("task") < prompt.index("Missing required fields")


async def test_repair_retry_carries_the_previous_reply(tmp_path):
    replies = iter([{"first": 1}, {"first": 1, "second": 2}])
    models, provider = await client(tmp_path, lambda role, system, user: next(replies))
    out = await models.complete_json("e", "solver", "You are the solver", "go", Two)
    assert (out.first, out.second) == (1, 2)
    retry = provider.calls[1]["user"]
    assert '{"first": 1}' in retry and "Missing required fields: second" in retry
