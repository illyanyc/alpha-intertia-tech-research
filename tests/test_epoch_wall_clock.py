"""An epoch past its wall-clock limit ends as an error with its record written (11 Dec 2026: a degraded epoch
ran past two hours and held the queue and a deploy behind it)."""

import asyncio

from research.epoch import EpochSpec
from test_lab_pipeline import CASIMIR, MatchGates, lab_runner, lab_script


class SlowLean(MatchGates):
    async def lean(self, deps, card, model=None):
        await asyncio.sleep(5)
        return await super().lean(deps, card, model)


async def test_an_epoch_past_its_wall_clock_limit_errors_and_writes_its_record(tmp_path):
    run, _ = await lab_runner(tmp_path, lab_script(decision="continue"), gates=SlowLean())
    run.models.ledger.caps = run.models.ledger.caps.model_copy(update={"epoch_minutes": 0.005})
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR, epoch_id="e-slow"))
    assert record.outcome == "error" and record.error == "wall-clock limit: the epoch ran past 0.005 minutes"
    assert record.card is not None and record.finished_at is not None
    assert (await run.sink.load("e-slow")).outcome == "error"


async def test_no_limit_by_default(tmp_path):
    run, _ = await lab_runner(tmp_path, lab_script())
    assert run.models.ledger.caps.epoch_minutes is None
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    assert record.outcome == "matched", record.error
