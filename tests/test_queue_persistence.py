"""Queued epochs survive an API restart. On 10 Dec 2026 a drained deploy would have dropped the grid G-2
epoch and the d1f757 re-certification waiting behind the running epoch: the queue lived only in memory."""

import asyncio

from research.epoch import EpochSpec
from research.queue import EpochManager


class Runner:
    def __init__(self) -> None:
        self.observer = None
        self.ran: list[str] = []

    async def run(self, spec: EpochSpec):
        self.ran.append(spec.epoch_id)


async def test_queued_epochs_are_reloaded_after_a_restart_and_leave_the_file_when_started(tmp_path):
    path = tmp_path / "queue.json"
    before = EpochManager(Runner(), pending_path=path)
    before.pause()
    before.start()
    g2 = before.submit(EpochSpec(corpus="energy-grid", phenomenon="G-2 critical load"))
    seed = before.submit(EpochSpec(corpus="energy-grid", phenomenon="phenomenon",
                                   seed_epoch="20261210T181433Z-d1f757"))
    await asyncio.sleep(0)
    await before.stop()

    runner = Runner()
    after = EpochManager(runner, pending_path=path)
    after.start()
    for _ in range(50):
        if len(runner.ran) == 2:
            break
        await asyncio.sleep(0.01)
    await after.stop()
    assert runner.ran == [g2.epoch_id, seed.epoch_id]
    assert after.state().queued == [] and EpochManager(Runner(), pending_path=path)._load_pending() == []


def test_a_corrupt_queue_file_starts_empty(tmp_path):
    path = tmp_path / "queue.json"
    path.write_text("{not json")
    assert EpochManager(Runner(), pending_path=path)._load_pending() == []
