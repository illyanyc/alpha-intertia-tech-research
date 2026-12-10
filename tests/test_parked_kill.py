"""A kill decided while the topic's core crawl is incomplete is parked and requeued when the core finishes
(WM-1, epoch 20261210T160147Z-76b707, killed at 672 of 4,138 core papers)."""

from datetime import timedelta

import pytest

from research.bulk.jobs import JobStore, core_progress
from research.epoch import EpochRecord, EpochSpec
from research.lab.agents import park_if_incomplete
from research.models import CoreProgress, EpochDecision, LabRecord
from test_lab_pipeline import CASIMIR, TRAVEL, lab_runner, lab_script
from test_selfdev_scheduler import PRESET, T0, WM_PRESET, make

KILL = EpochDecision(decision="kill", rationale="0 matched pairs in the corpus")
PARTIAL = CoreProgress(corpus="world-models", done=672, total=4138)


def test_kill_with_an_incomplete_core_is_parked_and_others_stand():
    parked = park_if_incomplete(KILL, PARTIAL)
    assert parked.decision == "parked" and "672 of 4,138 core papers (16%)" in parked.rationale
    assert parked.rationale.endswith(KILL.rationale)
    assert park_if_incomplete(KILL, CoreProgress(corpus="world-models", done=4138, total=4138)) == KILL
    assert park_if_incomplete(KILL, None) == KILL  # no crawl for the corpus: the kill is final
    go = EpochDecision(decision="continue", rationale="r")
    assert park_if_incomplete(go, PARTIAL) == go


def test_core_progress_counts_processed_core_papers_per_corpus(tmp_path):
    jobs = JobStore(tmp_path / "ingest.sqlite")
    wm, grid = jobs.create("wm", "world-models", {}, 5.0), jobs.create("grid", "energy-grid", {}, 5.0)
    jobs.add_papers(wm, 0, [(f"W{i}", {"openalex_id": f"W{i}", "title": "t"}, 0) for i in range(4)])
    jobs.add_papers(wm, 1, [("H1", {"openalex_id": "H1", "title": "t"}, 2)])
    jobs.add_papers(grid, 0, [("G1", {"openalex_id": "G1", "title": "t"}, 0)])
    jobs.mark(wm, "W0", "stored")
    jobs.mark(wm, "W1", "wanted")
    jobs.mark(grid, "G1", "stored")
    jobs.close()
    db = tmp_path / "ingest.sqlite"
    assert core_progress(db, "world-models") == CoreProgress(corpus="world-models", done=2, total=4)
    assert core_progress(db, "energy-grid").complete
    assert core_progress(db, "quantum") is None and core_progress(tmp_path / "none.sqlite", "quantum") is None


@pytest.mark.parametrize(("progress", "expected"), [(PARTIAL, "parked"), (None, "kill")])
async def test_the_lab_runner_parks_a_kill_while_the_core_crawl_runs(tmp_path, progress, expected):
    refused = {"corpus": "quantum", "phenomenon": TRAVEL, "refused": True, "statement": "no matched pair",
               "steps": [], "constraints": [], "supported_by": [], "ruled_out_by": [], "falsifier": "",
               "math_claims": [], "inputs": [], "predictions": {}, "prediction_units": {}, "confidence": "none"}
    run, _ = await lab_runner(tmp_path, lab_script(card=refused, phenomenon=TRAVEL, corpus="quantum", decision="kill"))
    run.core_progress = lambda corpus: progress.model_copy(update={"corpus": corpus}) if progress else None
    record = await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL))
    assert record.lab.decision.decision == expected, record.error
    assert (record.lab.parked_at is not None) == (expected == "parked")


def parked_record(epoch_id: str, phenomenon: str, started) -> EpochRecord:
    return EpochRecord(epoch_id=epoch_id, spec=EpochSpec(corpus="world-models", phenomenon=phenomenon,
                                                         config_name="world-models-001"),
                       prompt_version=1, git_rev="abc", started_at=started, finished_at=started + timedelta(minutes=5),
                       outcome="refused", lab=LabRecord(decision=park_if_incomplete(KILL, PARTIAL), parked_at=PARTIAL))


async def test_scheduler_requeues_a_parked_sub_question_in_its_topics_slot_once_core_is_complete(tmp_path):
    s, svc, *_ = make(tmp_path, rotation=["world-models-001"], dev_cycle_after_epoch=False)

    async def presets():
        return [PRESET, WM_PRESET]

    svc.presets = presets
    svc.recs = [parked_record("p1", "wm\n\nSub-question WM-1", T0 - timedelta(hours=8))]
    svc.st["core_crawl"] = {"world-models": {"done": 672, "total": 4138, "complete": False}}
    await s.tick(T0)
    assert svc.submitted[-1].phenomenon == "wm\n\nSub-question WM-1"  # the normal rotation (focus 0)
    svc.st["core_crawl"]["world-models"].update(done=4138, complete=True)
    await s.tick(T0 + timedelta(hours=8, minutes=1))
    assert svc.submitted[-1].phenomenon == "wm\n\nSub-question WM-1" and s.state.requeued == ["p1"]
    assert s.state.focus_index["world-models-001"] == 1  # the requeue took the slot without advancing the agenda
    await s.tick(T0 + timedelta(hours=16, minutes=2))
    assert svc.submitted[-1].phenomenon == "wm\n\nSub-question WM-2" and s.state.requeued == ["p1"]


async def test_a_grid_kill_is_parked_and_requeued_the_same_way(tmp_path):
    s, svc, *_ = make(tmp_path, dev_cycle_after_epoch=False)
    grid = parked_record("g1", PRESET["phenomenon"], T0 - timedelta(hours=8))
    grid.spec = grid.spec.model_copy(update={"corpus": "energy-grid", "config_name": "grid-stability-001"})
    svc.recs = [grid]
    svc.st["core_crawl"] = {"energy-grid": {"done": 6507, "total": 6507, "complete": True}}
    await s.tick(T0)
    assert s.state.requeued == ["g1"] and svc.submitted[-1].config_name == "grid-stability-001"


async def test_the_pi_cannot_choose_parked(tmp_path):
    run, _ = await lab_runner(tmp_path, lab_script(decision="parked"))
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    assert record.outcome == "error" and "the runner sets parked" in record.error
