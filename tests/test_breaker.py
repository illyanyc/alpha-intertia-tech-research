"""Per-topic circuit breaker (10-11 Dec 2026: $88 overnight with every grid epoch blocked on the same checks)."""

from datetime import timedelta

from research.breaker import COOLDOWN, topic_pauses
from research.checks import CheckResult
from research.epoch import EpochRecord, EpochSpec
from test_selfdev_scheduler import PRESET, T0, WM_PRESET, topic_scheduler


def rec(i, *, config="grid-stability-001", corpus="energy-grid", outcome="blocked", failed=("Model", "Citations"),
        error=None, rev="abc", seed=None):
    checks = [CheckResult(name=n, passed=n not in failed) for n in ("Pack", "Lean", "Model", "Citations")]
    started = T0 + timedelta(minutes=30 * i)
    return EpochRecord(epoch_id=f"e{i}", spec=EpochSpec(corpus=corpus, phenomenon="grid question", config_name=config,
                                                         seed_epoch=seed),
                       prompt_version=1, git_rev=rev, started_at=started, finished_at=started + timedelta(minutes=20),
                       outcome=outcome, error=error, checks=checks)


AFTER = T0 + timedelta(minutes=95)  # just after the third epoch finished


def test_three_in_a_row_on_the_same_check_pause_the_topic():
    pauses = topic_pauses([rec(0), rec(1), rec(2)], git_rev="abc", now=AFTER)
    assert len(pauses) == 1
    p = pauses[0]
    assert (p.config_name, p.failing, p.epochs) == ("grid-stability-001", "Model", ["e2", "e1", "e0"])
    assert p.until == p.since + COOLDOWN


def test_no_pause_for_two_failures_a_success_in_between_or_different_checks():
    assert topic_pauses([rec(0), rec(1)], git_rev="abc", now=AFTER) == []
    assert topic_pauses([rec(0), rec(1, outcome="refused", failed=()), rec(2)], git_rev="abc", now=AFTER) == []
    assert topic_pauses([rec(0, failed=("Lean",)), rec(1), rec(2)], git_rev="abc", now=AFTER) == []
    seeded = [rec(0), rec(1), rec(2, seed="20261210T181433Z-d1f757")]
    assert topic_pauses(seeded, git_rev="abc", now=AFTER) == []


def test_errors_at_the_same_stage_count_as_the_same_failure():
    credits = "BadRequestError: anthropic: Your credit balance is too low"
    rows = [rec(i, outcome="error", error=credits + f" (request {i})") for i in range(3)]
    assert topic_pauses(rows, git_rev="abc", now=AFTER)[0].failing == "error: BadRequestError: anthropic"


def test_a_deploy_or_the_cooldown_ends_the_pause():
    rows = [rec(0), rec(1), rec(2)]
    assert topic_pauses(rows, git_rev="def", now=AFTER) == []
    assert topic_pauses(rows, git_rev="abc", now=rows[2].finished_at + COOLDOWN) == []
    # the probe after a deploy fails the same way: paused again at once
    assert topic_pauses([*rows, rec(3, rev="def")], git_rev="def", now=T0 + timedelta(minutes=125))


def test_topics_are_separate():
    rows = [rec(0), rec(1), rec(2), rec(3, config="world-models-001", corpus="world-models", outcome="refused")]
    assert [p.config_name for p in topic_pauses(rows, git_rev="abc", now=AFTER)] == ["grid-stability-001"]


async def test_the_scheduler_skips_a_paused_topic_and_keeps_the_others_running(tmp_path):
    s, svc, _ = topic_scheduler(tmp_path)
    s.config.continuous = True
    p = topic_pauses([rec(0), rec(1), rec(2)], git_rev="abc", now=AFTER)[0]
    svc.st["paused_topics"] = [p.model_dump(mode="json")]
    for minute in range(3):
        await s.tick(AFTER + timedelta(minutes=minute))
    assert [x.config_name for x in svc.submitted] == ["world-models-001"] * 3
    assert any("topic paused: Model failing" in n for n in s.store.status()["notes"])
    svc.st["paused_topics"] = []
    await s.tick(AFTER + timedelta(minutes=5))
    assert svc.submitted[-1].config_name == PRESET["name"] != WM_PRESET["name"]


def test_degraded_epochs_count_toward_the_breaker():
    rows = [rec(0), rec(1), rec(2)]
    for r in rows[1:]:
        r.spec.degraded = True
    assert topic_pauses(rows, git_rev="abc", now=AFTER)[0].epochs == ["e2", "e1", "e0"]
