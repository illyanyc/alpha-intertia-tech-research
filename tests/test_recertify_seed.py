"""A seeded epoch re-certifies an earlier card: grid epoch 20261210T181433Z-d1f757 pinned its numbers, then
the Lean step was cut off at the output limit, so its formalization and notebook never ran."""

import pytest

from research.epoch import EpochSpec
from test_lab_pipeline import CARD, CASIMIR, TRAVEL, MatchGates, lab_runner, lab_script

SEED = "20261210T181433Z-d1f757"


class CutOffLean(MatchGates):
    async def lean(self, deps, card, model=None):
        raise ValueError("lean: LeanProof invalid after 3 attempts: empty output: stopped at the output limit")


async def test_a_seeded_epoch_runs_only_the_certification_stages_on_the_seed_card(tmp_path):
    run, provider = await lab_runner(tmp_path, lab_script(), gates=CutOffLean())
    first = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR, epoch_id=SEED))
    assert first.outcome == "error" and first.lean is None

    run.gates = MatchGates()
    before = len(provider.calls)
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR, seed_epoch=SEED))
    assert record.outcome == "matched", record.error
    roles = [c["role"] for c in provider.calls[before:]]
    assert "research" not in roles and "solver" not in roles
    assert roles.count("pi") == 1  # the decision only; the agenda is the seed's
    assert record.lean is not None and record.model.matched
    assert record.card.predictions == first.card.predictions and record.pack == first.pack
    assert [r.artifact for r in record.lab.referees] == ["card", "work"]
    assert record.lab.agenda == first.lab.agenda
    assert any(SEED in n for n in record.lab.notes)


async def test_a_seed_must_be_an_accepted_card_on_the_same_question(tmp_path):
    refused = {"corpus": "quantum", "phenomenon": TRAVEL, "refused": True, "statement": "no hit",
               "steps": [], "constraints": [], "supported_by": [], "ruled_out_by": [], "falsifier": "",
               "math_claims": [], "inputs": [], "predictions": {}, "prediction_units": {}, "confidence": "none"}
    run, _ = await lab_runner(tmp_path, lab_script(card=refused, phenomenon=TRAVEL, corpus="quantum", decision="kill"))
    await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL, epoch_id=SEED))
    refusal = await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL, seed_epoch=SEED))
    assert refusal.outcome == "error" and "nothing to certify" in refusal.error
    other = await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL + " Again.", seed_epoch=SEED))
    assert other.outcome == "error" and "different question" in other.error
    missing = await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL, seed_epoch="20261210T000000Z-000000"))
    assert missing.outcome == "error" and "no saved lab agenda" in missing.error


def test_seed_epoch_ids_are_validated():
    with pytest.raises(ValueError):
        EpochSpec(corpus="quantum", phenomenon=TRAVEL, seed_epoch="../records/x")


async def test_a_major_seed_is_recomputed_and_a_seed_task_revises_its_card_once(tmp_path):
    """G-2 epoch 49b43e: Validator A said "major" twice, the notebook matched and Lean proved 5 of 5; the re-run
    adds an explicit critical-job-size prediction through one solver revision."""
    revised = {**CARD, "predictions": {**CARD["predictions"], "critical_job_mw": 274.0},
               "prediction_units": {**CARD["prediction_units"], "critical_job_mw": "MW"}}
    script = lab_script(card_verdicts=("major", "major"), decision="continue")
    run, provider = await lab_runner(tmp_path, script)
    first = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR, epoch_id=SEED))
    assert [r.verdict for r in first.lab.referees if r.artifact == "card"] == ["major", "major"]

    def respond(role, system, user):
        if role == "solver":
            assert "Request:\nAdd critical_job_mw" in user and '"pressure_pa"' in user
            return revised
        return lab_script(card_verdicts=("minor",), decision="continue")(role, system, user)

    run2, provider2 = await lab_runner(tmp_path, respond)
    record = await run2.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR, seed_epoch=SEED,
                                      seed_task="Add critical_job_mw: the job size in MW where the bound reaches L."))
    roles = [c["role"] for c in provider2.calls]
    assert roles.count("solver") == 1 and "research" not in roles
    assert record.card.predictions["critical_job_mw"] == 274.0 and record.model is not None
    assert [r.verdict for r in record.lab.referees if r.artifact == "card"] == ["major", "major", "minor"]
    assert any("seed card revised once" in n for n in record.lab.notes)


async def test_a_major_seed_without_an_accepted_revision_can_never_match(tmp_path):
    """#108 relaxes only which seeds may be recomputed; certification still needs the final card accepted."""
    run, _ = await lab_runner(tmp_path, lab_script(card_verdicts=("major", "major"), decision="continue"))
    await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR, epoch_id=SEED))
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR, seed_epoch=SEED))
    assert record.model is not None and record.model.matched  # the notebook reproduces the card
    assert record.outcome == "blocked"  # but a card the referee left at "major" is not certified
