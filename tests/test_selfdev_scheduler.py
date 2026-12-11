from datetime import UTC, datetime, timedelta

import pytest

from research.checks import CheckResult
from research.epoch import EpochRecord, EpochSpec, UsageLine
from research.evals import CaseResult, EvalReport
from research.selfdev.bot import BotError, PRStatus, TrackedPR
from research.selfdev.control import AutonomyStore
from research.selfdev.developer import unified
from research.selfdev.guard import evaluate, parse_unified_diff
from research.selfdev.models import CheckpointRequest, CodeChange, CodeProposal
from research.selfdev.regression import epoch_regressions
from research.selfdev.scheduler import AutonomyConfig, Scheduler
from research.spend import Caps

T0 = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
PHENOMENON = "grid resonance near the damping limit"
PRESET = {"name": "grid-stability-001", "corpus": "energy-grid", "phenomenon": PHENOMENON}


def rec(epoch_id, started, outcome="matched", failed=(), phenomenon=PHENOMENON, error=None):
    checks = [CheckResult(name=n, passed=n not in failed) for n in ("Pack", "Refusal", "Lean", "Model")]
    return EpochRecord(epoch_id=epoch_id, spec=EpochSpec(corpus="energy-grid", phenomenon=phenomenon),
                       prompt_version=1, git_rev="abc", started_at=started, finished_at=started + timedelta(minutes=5),
                       outcome=outcome, error=error, checks=checks)


class FakeService:
    def __init__(self):
        self.recs = []
        self.submitted = []
        self.st = {"providers": ["anthropic"], "prices_confirmed": True, "epochs_today": 0,
                   "caps": {"confirmed": True, "epoch_usd": 2, "day_usd": 10, "month_usd": 150, "epochs_per_day": 3},
                   "spend": {"day_usd": 0.0, "month_usd": 0.0},
                   "queue": {"paused": False, "running": None, "queued": 0}}

    async def status(self):
        return self.st

    async def presets(self):
        return [PRESET]

    async def submit(self, spec):
        self.submitted.append(spec)
        return f"e{len(self.submitted)}"

    async def records(self, limit=50):
        return list(self.recs)


class FakeBot:
    def __init__(self, can_push=True):
        self._can_push = can_push
        self.opened, self.merged, self.closed, self.reverted = [], [], [], []
        self.states = {}
        self.deployed_shas = set()
        self.revert_fails = False
        self.eval_requests = []

    @property
    def can_push(self):
        return self._can_push

    async def open_pr(self, proposal):
        pr = TrackedPR(number=100 + len(self.opened), url=f"https://gh/pr/{100 + len(self.opened)}",
                       branch=proposal.branch, epoch_id=proposal.epoch_id, head_sha="h" * 40,
                       title=f"selfdev: {proposal.summary}", files=[c.path for c in proposal.changes])
        self.opened.append(pr)
        return pr

    async def status(self, pr):
        return self.states.get(pr.number, PRStatus("pending", "waiting for: evals"))

    async def merge(self, pr):
        self.merged.append(pr.number)
        return f"m{pr.number}".ljust(40, "0")

    async def close(self, pr, reason):
        self.closed.append((pr.number, reason))

    async def request_evals(self, pr, baseline):
        self.eval_requests.append((pr.number, baseline))

    async def revert(self, merge_sha, epoch_id, reason):
        if self.revert_fails:
            raise BotError("push rejected")
        pr = TrackedPR(number=900 + len(self.reverted), url="https://gh/pr/revert",
                       branch=f"selfdev/revert-{merge_sha[:12]}", epoch_id=epoch_id, head_sha="r" * 40,
                       title="revert", revert=True, reverts_sha=merge_sha)
        self.reverted.append((merge_sha, reason))
        return pr

    def deployed(self, sha):
        return sha in self.deployed_shas


class FakeDeveloper:
    def __init__(self, actionable=True, checkpoints=()):
        self.actionable, self.checkpoints, self.runs = actionable, list(checkpoints), []

    async def run(self, epoch_id):
        self.runs.append(epoch_id)
        changes = [CodeChange(path="src/research/agents/solver.py", content="x = 1\n")] if self.actionable else []
        verdict = None
        if changes:
            verdict = evaluate(parse_unified_diff(unified(changes[0].path, "x = 0\n", "x = 1\n")),
                               f"selfdev/{epoch_id}")
        return CodeProposal(epoch_id=epoch_id, branch=f"selfdev/{epoch_id}", base_rev="abc", summary="tune solver",
                            rationale="r", changes=changes, diff="", verdict=verdict, checkpoints=self.checkpoints)


class FakeEvals:
    def __init__(self, reports):
        self.reports = list(reports)

    async def run(self, out):
        report = self.reports.pop(0)
        out.write_text(report.model_dump_json())
        return report


EVAL_CAPS = Caps(confirmed=True, epoch_usd=0.5, day_usd=10, month_usd=40, epochs_per_day=18)


def make(tmp_path, *, automerge=True, can_push=True, developer=None, evals=None, eval_caps=EVAL_CAPS, **cfg):
    store = AutonomyStore(tmp_path)
    config = AutonomyConfig(automerge=automerge, research_every_hours=8, review_wait_minutes=0, nightly_eval=False,
                            **cfg)
    svc, bot, dev = FakeService(), FakeBot(can_push), developer or FakeDeveloper()
    return Scheduler(config, store, svc, bot, dev, evals, eval_caps=eval_caps), svc, bot, dev, store


async def test_epoch_is_submitted_when_due_and_caps_allow(tmp_path):
    s, svc, *_ = make(tmp_path)
    assert await s.tick(T0) == "running"
    assert [x.config_name for x in svc.submitted] == ["grid-stability-001"]
    await s.tick(T0 + timedelta(hours=1))
    assert len(svc.submitted) == 1
    svc.st["epochs_today"] = 3
    await s.tick(T0 + timedelta(hours=9))
    assert len(svc.submitted) == 1 and "epochs-per-day" in s.store.status()["notes"][0]
    svc.st["epochs_today"], svc.st["spend"]["day_usd"] = 0, 10.0
    await s.tick(T0 + timedelta(hours=10))
    assert len(svc.submitted) == 1
    svc.st["spend"]["day_usd"] = 0
    await s.tick(T0 + timedelta(hours=11))
    assert len(svc.submitted) == 2


async def test_service_restart_is_retried_and_its_error_clears_even_while_paused(tmp_path):
    s, svc, *_ = make(tmp_path)
    s.service_retry_s = 0
    real, down = svc.status, {"n": 0}

    async def flaky():
        if down["n"] > 0:
            down["n"] -= 1
            raise ConnectionError("All connection attempts failed")
        return await real()

    svc.status = flaky
    down["n"] = 2  # a deploy restart: the API comes back within the retries
    assert await s.tick(T0) == "running" and s.store.status()["last_error"] is None
    down["n"] = 99
    assert await s.tick(T0 + timedelta(minutes=1)) == "waiting"
    assert s.store.status()["last_error"].startswith("service unreachable")
    s.store.set_control(paused=True)
    down["n"] = 0
    assert await s.tick(T0 + timedelta(minutes=2)) == "paused"
    assert s.store.status()["last_error"] is None


@pytest.mark.parametrize("control", [{"killed": True}, {"paused": True}])
async def test_kill_and_pause_stop_new_work(tmp_path, control):
    s, svc, bot, dev, store = make(tmp_path)
    store.set_control(**control)
    svc.recs.append(rec("e0", T0 - timedelta(hours=1)))
    state = await s.tick(T0)
    assert state == ("killed" if control.get("killed") else "paused")
    assert svc.submitted == [] and dev.runs == [] and bot.opened == []


async def test_full_cycle_merge_verify(tmp_path):
    s, svc, bot, dev, store = make(tmp_path)
    svc.recs.append(rec("e0", T0 - timedelta(hours=1)))
    await s.tick(T0)
    assert dev.runs == ["e0"] and len(bot.opened) == 1
    pr = bot.opened[0]
    bot.states[pr.number] = PRStatus("green", "all checks passed")
    await s.tick(T0 + timedelta(minutes=10))
    assert bot.merged == [pr.number] and s.state.open_prs == []
    sha = s.state.merged[0].merge_sha
    await s.tick(T0 + timedelta(minutes=12))
    assert dev.runs == ["e0"]  # one change in flight: no new dev cycle before verification
    bot.deployed_shas.add(sha)
    await s.tick(T0 + timedelta(minutes=15))
    assert s.state.merged[0].deployed_at is not None
    svc.recs.append(rec("e1", T0 + timedelta(minutes=20)))
    await s.tick(T0 + timedelta(minutes=40))
    assert s.state.merged[0].verified and bot.reverted == []
    digest = store.digest(T0.date())
    assert "opened #100" in digest and "merged #100" in digest and "verified #100" in digest


async def test_automerge_off_or_no_token_leaves_the_pr(tmp_path):
    s, svc, bot, *_ = make(tmp_path, automerge=False)
    svc.recs.append(rec("e0", T0 - timedelta(hours=1)))
    await s.tick(T0)
    bot.states[bot.opened[0].number] = PRStatus("green")
    await s.tick(T0 + timedelta(minutes=5))
    assert bot.merged == [] and "auto-merge is off" in " ".join(store_notes(s))

    s2, svc2, bot2, dev2, store2 = make(tmp_path / "b", can_push=False)
    svc2.recs.append(rec("e0", T0 - timedelta(hours=1)))
    await s2.tick(T0)
    assert dev2.runs == ["e0"] and bot2.opened == []
    assert "no GitHub token" in store2.digest(T0.date())


def store_notes(s):
    return s.store.status()["notes"]


async def test_failed_gate_closes_the_pr_and_guard_failure_opens_a_checkpoint(tmp_path):
    s, svc, bot, dev, store = make(tmp_path)
    svc.recs.append(rec("e0", T0 - timedelta(hours=1)))
    await s.tick(T0)
    bot.states[100] = PRStatus("failed", "failed checks: evals")
    await s.tick(T0 + timedelta(minutes=5))
    assert bot.closed == [(100, "failed checks: evals")] and s.state.open_prs == []
    svc.recs.append(rec("e1", T0 + timedelta(minutes=6)))
    await s.tick(T0 + timedelta(minutes=20))
    bot.states[101] = PRStatus("failed", "failed checks: guard", guard_failed=True)
    await s.tick(T0 + timedelta(minutes=25))
    assert [c.kind for c in store.open_checkpoints()] == ["protected_core"]


async def test_developer_checkpoints_are_raised(tmp_path):
    dev = FakeDeveloper(actionable=False, checkpoints=[CheckpointRequest(kind="cap_increase", detail="raise day cap")])
    s, svc, bot, _, store = make(tmp_path, developer=dev)
    svc.recs.append(rec("e0", T0 - timedelta(hours=1)))
    await s.tick(T0)
    assert [c.kind for c in store.open_checkpoints()] == ["cap_increase"] and bot.opened == []


async def merged_and_deployed(s, svc, bot, at, epoch="e0"):
    svc.recs.append(rec(epoch, at - timedelta(hours=1)))
    await s.tick(at)
    pr = bot.opened[-1]
    bot.states[pr.number] = PRStatus("green")
    await s.tick(at + timedelta(minutes=5))
    sha = s.state.merged[-1].merge_sha
    bot.deployed_shas.add(sha)
    await s.tick(at + timedelta(minutes=10))
    return sha


async def test_regression_on_the_next_epoch_rolls_back(tmp_path):
    s, svc, bot, dev, store = make(tmp_path)
    sha = await merged_and_deployed(s, svc, bot, T0)
    svc.recs.append(rec("e1", T0 + timedelta(minutes=15), outcome="blocked", failed=("Model",)))
    await s.tick(T0 + timedelta(minutes=30))
    assert bot.reverted and bot.reverted[0][0] == sha and "Model" in bot.reverted[0][1]
    assert s.state.consecutive_rollbacks == 1 and s.state.open_prs[0].revert
    bot.states[s.state.open_prs[0].number] = PRStatus("green")
    store.set_control(paused=True)
    await s.tick(T0 + timedelta(minutes=35))  # reverts still merge while paused
    assert 900 in bot.merged and "rolling back #100" in store.digest(T0.date())


async def test_a_billing_error_never_judges_a_merge(tmp_path):
    """11 Dec 2026: epochs errored with "400 Your credit balance is too low"; counted as regressions, they would
    have rolled back whatever had just merged."""
    s, svc, bot, dev, store = make(tmp_path)
    sha = await merged_and_deployed(s, svc, bot, T0)
    svc.recs.append(rec("e1", T0 + timedelta(minutes=15), outcome="error",
                        error="BadRequestError: 400 Your credit balance is too low to access the Anthropic API."))
    await s.tick(T0 + timedelta(minutes=30))
    assert bot.reverted == [] and not s.state.merged[-1].verified
    svc.recs.append(rec("e2", T0 + timedelta(minutes=40)))
    await s.tick(T0 + timedelta(minutes=50))
    assert bot.reverted == [] and s.state.merged[-1].verified and s.state.merged[-1].merge_sha == sha


async def test_three_rollbacks_open_a_checkpoint_and_stop_dev_cycles(tmp_path):
    s, svc, bot, dev, store = make(tmp_path)
    for i in range(3):
        at = T0 + timedelta(hours=2 * i)
        await merged_and_deployed(s, svc, bot, at, epoch=f"b{i}")
        svc.recs.append(rec(f"c{i}", at + timedelta(minutes=15), outcome="error", error="boom"))
        await s.tick(at + timedelta(minutes=30))
        bot.states[s.state.open_prs[0].number] = PRStatus("green")
        await s.tick(at + timedelta(minutes=35))
    assert s.state.consecutive_rollbacks == 3
    (cp,) = store.open_checkpoints("rollbacks")
    runs = len(dev.runs)
    svc.recs.append(rec("d0", T0 + timedelta(hours=7)))
    await s.tick(T0 + timedelta(hours=7, minutes=30))
    assert len(dev.runs) == runs and not s.automerge
    store.resolve_checkpoint(cp.id, "looked at it")
    await s.tick(T0 + timedelta(hours=8))
    assert s.state.consecutive_rollbacks == 0 and len(dev.runs) == runs + 1


async def test_undeployed_merge_rolls_back_and_failed_revert_pauses(tmp_path):
    s, svc, bot, dev, store = make(tmp_path, deploy_timeout_minutes=30)
    svc.recs.append(rec("e0", T0 - timedelta(hours=1)))
    await s.tick(T0)
    bot.states[100] = PRStatus("green")
    await s.tick(T0 + timedelta(minutes=5))
    bot.revert_fails = True
    await s.tick(T0 + timedelta(minutes=50))
    assert store.control().paused and store.open_checkpoints("rollbacks")


class SpendingEvals(FakeEvals):
    async def run(self, out):
        report = self.reports.pop(0)
        out.write_text('{"report": ' + report.model_dump_json() + ', "spend": {"day_usd": 6.5, "month_usd": 6.5}}')
        return report


async def test_weekly_eval_regression_rolls_back_and_runs_at_most_weekly(tmp_path):
    good = EvalReport(prompt_version=1, results=[CaseResult(id="pc", kind="positive_control", status="pass")])
    bad = EvalReport(prompt_version=1, results=[CaseResult(id="pc", kind="positive_control", status="fail")])
    s, svc, bot, dev, store = make(tmp_path, evals=SpendingEvals([good, bad]))
    s.config.nightly_eval, s.config.nightly_eval_hour = True, 3
    night1 = T0.astimezone().replace(hour=3, minute=0)
    await s.tick(night1)
    assert s.state.last_nightly == night1.date()
    assert s.state.eval_spend[night1.strftime("%Y-%m")] == 6.5  # actual spend from the report
    await s.tick(night1 + timedelta(days=1))
    assert s.state.last_nightly == night1.date()  # not again within a week
    sha = await merged_and_deployed(s, svc, bot, night1 + timedelta(days=1, hours=2))
    svc.recs.append(rec("ok", night1 + timedelta(days=1, hours=3)))
    await s.tick(night1 + timedelta(days=1, hours=4))
    assert s.state.merged[-1].verified
    await s.tick(night1 + timedelta(days=7))
    assert bot.reverted and bot.reverted[-1][0] == sha and "weekly eval regressed" in bot.reverted[-1][1]


async def test_evals_are_requested_only_within_the_monthly_budget(tmp_path):
    s, svc, bot, dev, store = make(tmp_path)
    svc.recs.append(rec("e0", T0 - timedelta(hours=1)))
    await s.tick(T0)
    (pr,) = bot.opened
    bot.states[pr.number] = PRStatus("needs_evals", "test and guard are green")
    await s.tick(T0 + timedelta(minutes=5))
    assert bot.eval_requests == [(pr.number, None)] and s.state.open_prs[0].evals_requested
    assert s.state.eval_spend[T0.strftime("%Y-%m")] == 9.0  # worst case: 18 epochs x $0.50
    s.state.eval_spend[T0.strftime("%Y-%m")] = 35.0
    s.state.open_prs[0].evals_requested = False
    await s.tick(T0 + timedelta(minutes=10))
    assert len(bot.eval_requests) == 1 and "waits for eval budget" in " ".join(store.status()["notes"])
    assert store.status()["eval_budget"] == {"month_usd": 40.0, "spent_usd": 35.0, "run_worst_case_usd": 9.0}


async def test_unconfirmed_eval_caps_never_spend(tmp_path):
    s, svc, bot, *_ = make(tmp_path, eval_caps=EVAL_CAPS.model_copy(update={"confirmed": False}))
    svc.recs.append(rec("e0", T0 - timedelta(hours=1)))
    await s.tick(T0)
    bot.states[bot.opened[0].number] = PRStatus("needs_evals")
    await s.tick(T0 + timedelta(minutes=5))
    assert bot.eval_requests == []


def test_epoch_regressions():
    base = rec("a", T0)
    assert epoch_regressions(base, rec("b", T0)) == []
    assert "errored" in epoch_regressions(base, rec("b", T0, outcome="error", error="x"))[0]
    assert "now fail: Lean" in epoch_regressions(base, rec("b", T0, failed=("Lean",)))[0]
    assert "outcome fell matched -> blocked" in epoch_regressions(base, rec("b", T0, outcome="blocked"))[-1]
    other = rec("b", T0, outcome="refused", phenomenon="time travel to 1900")
    assert epoch_regressions(base, other) == []


class GraphService(FakeService):
    def __init__(self):
        super().__init__()
        self.graph_calls = []
        self.previous = None

    async def graph_job(self, *, concepts):
        self.graph_calls.append(concepts)
        return {"started": {"job_id": f"g{len(self.graph_calls)}", "status": "running"}, "previous": self.previous}


async def test_graph_job_runs_nightly_and_checks_the_crawl_only_where_enabled(tmp_path):
    hour = T0.astimezone().hour
    s, _, _, _, store = make(tmp_path, graph_nightly=True, graph_nightly_hour=hour, graph_crawl_check_minutes=60)
    svc = GraphService()
    s.service = svc
    await s.tick(T0)
    assert svc.graph_calls == []  # the host did not opt in (RESEARCH_GRAPH_SCHEDULE unset)
    s.graph_schedule = True
    await s.tick(T0)
    assert svc.graph_calls == [True]  # nightly hour: concepts, rebuild, backup
    await s.tick(T0 + timedelta(minutes=10))
    assert svc.graph_calls == [True]
    svc.previous = {"job_id": "g1", "status": "done", "concepts": {"extracted": 12, "spend_usd": 0.01},
                    "build": {"build_id": "b2", "in_corpus": 500, "concepts": 900}}
    await s.tick(T0 + timedelta(minutes=61))
    assert svc.graph_calls == [True, False]  # crawl check: free rebuild only if papers were added
    digest = store.digest((T0 + timedelta(minutes=61)).astimezone().date().isoformat())
    assert "graph job g1: done" in digest and "build b2: 500 papers" in digest
    await s.tick(T0 + timedelta(days=1))
    assert svc.graph_calls == [True, False, True]
    assert store.status()["graph"]["scheduled"] is True


WM_PRESET = {"name": "world-models-001", "corpus": "world-models", "phenomenon": "wm",
             "phenomena": ["wm\n\nSub-question WM-1", "wm\n\nSub-question WM-2"], "ready": True}
TOPIC_ROTATION = ["grid-stability-001", "grid-stability-001", "world-models-001"]


def topic_scheduler(tmp_path, wm_ready=True):
    s, svc, *_ = make(tmp_path, rotation=TOPIC_ROTATION, dev_cycle_after_epoch=False)
    wm = {**WM_PRESET, "ready": wm_ready, "ready_reason": "" if wm_ready else "3 of 25 required seed sources"}

    async def presets():
        return [PRESET, wm]

    svc.presets = presets
    return s, svc, wm


async def run_days(s, svc, days, start_day=0):
    for slot in range(3 * start_day, 3 * (start_day + days)):
        svc.st["epochs_today"] = slot % 3
        await s.tick(T0 + timedelta(hours=8 * slot, minutes=1))


async def test_world_models_runs_once_a_day_and_rotates_its_sub_questions(tmp_path):
    s, svc, _ = topic_scheduler(tmp_path)
    await run_days(s, svc, 3)
    names = [x.config_name for x in svc.submitted]
    assert len(names) == 9 and names.count("world-models-001") == 3 and names.count("grid-stability-001") == 6
    for day in range(3):
        assert names[3 * day:3 * day + 3].count("grid-stability-001") == 2
    wm = [x.phenomenon for x in svc.submitted if x.config_name == "world-models-001"]
    assert wm == ["wm\n\nSub-question WM-1", "wm\n\nSub-question WM-2", "wm\n\nSub-question WM-1"]
    assert all(x.phenomenon == PHENOMENON for x in svc.submitted if x.config_name == "grid-stability-001")


async def test_world_models_waits_for_its_start_gate_and_grid_takes_the_slot(tmp_path):
    s, svc, wm = topic_scheduler(tmp_path, wm_ready=False)
    await run_days(s, svc, 1)
    assert [x.config_name for x in svc.submitted] == ["grid-stability-001"] * 3
    assert s.state.focus_index == {}
    wm["ready"] = True
    await run_days(s, svc, 1, start_day=1)
    assert [x.config_name for x in svc.submitted][3:] == ["grid-stability-001", "grid-stability-001",
                                                          "world-models-001"]


async def test_no_ready_config_submits_nothing(tmp_path):
    s, svc, *_ = make(tmp_path, rotation=["world-models-001"])

    async def presets():
        return [{**WM_PRESET, "ready": False}]

    svc.presets = presets
    await s.tick(T0)
    assert svc.submitted == []


WM = {"name": "world-models-001", "corpus": "world-models", "phenomenon": "world model physics"}


async def test_continuous_mode_starts_the_next_epoch_as_soon_as_the_queue_is_free(tmp_path):
    s, svc, *_ = make(tmp_path, continuous=True)
    assert await s.tick(T0) == "running" and len(svc.submitted) == 1
    await s.tick(T0 + timedelta(minutes=20))  # minutes later, not 8 hours: continuous
    assert len(svc.submitted) == 2
    svc.st["queue"]["running"] = "e2"
    await s.tick(T0 + timedelta(minutes=21))
    assert len(svc.submitted) == 2  # never while one runs


async def test_a_used_pace_pauses_until_the_next_day(tmp_path):
    s, svc, *_ = make(tmp_path, continuous=True)
    svc.st["pace"] = {"can_start": False, "reason": "today's pace is used", "next_start": "2026-12-11T00:00:00-05:00"}
    await s.tick(T0)
    assert svc.submitted == [] and "paused until 2026-12-11" in s.store.status()["notes"][0]
    svc.st["pace"]["can_start"] = True
    await s.tick(T0 + timedelta(minutes=1))
    assert len(svc.submitted) == 1


async def test_a_pack_ingest_or_core_crawl_gives_its_topic_the_next_epoch(tmp_path):
    s, svc, *_ = make(tmp_path, continuous=True, rotation=["grid-stability-001", "grid-stability-001",
                                                           "world-models-001"])
    svc.presets = lambda: _presets([PRESET, WM])  # noqa: E731 - both topics configured
    svc.st["packs"] = {"energy-grid": "2026-12-10T17:00:00"}
    svc.st["core_crawl"] = {"world-models": {"complete": True}}
    svc.st["queue"]["running"] = "busy"
    await s.tick(T0)  # first tick: records the current events, fires none
    assert s.state.priority == []
    svc.st["core_crawl"] = {"world-models": {"complete": True}, "energy-grid": {"complete": False}}
    svc.st["packs"] = {"energy-grid": "2026-12-10T17:50:00"}  # a new pack ingest
    await s.tick(T0 + timedelta(minutes=1))
    assert s.state.priority == ["energy-grid"]
    svc.st["queue"]["running"] = None
    slot = s.state.rotation_index
    await s.tick(T0 + timedelta(minutes=2))
    assert svc.submitted[-1].corpus == "energy-grid" and s.state.rotation_index == slot  # no rotation slot used
    assert "event pack:energy-grid" in (s.store.digest(T0.date().isoformat()) or "")


async def _presets(items):
    return items


class BillingService(FakeService):
    def __init__(self):
        super().__init__()
        self.block = {"anthropic": {"provider": "anthropic", "since": "2026-12-11T12:11:16Z",
                                    "error": "Your credit balance is too low"}}
        self.st["provider_billing"] = {"blocked": self.block}
        self.probes = 0
        self.probe_ok = False

    async def probe_billing(self):
        self.probes += 1
        if self.probe_ok:
            self.st["provider_billing"] = {"blocked": {}}
            return {"results": {"anthropic": "ok"}, "released": 2, "provider_billing": {"blocked": {}}}
        return {"results": {"anthropic": "BadRequestError: credit"}, "released": 0,
                "provider_billing": {"blocked": self.block}}


async def test_billing_block_probes_every_ten_minutes_runs_only_degraded_epochs_and_resumes(tmp_path):
    store = AutonomyStore(tmp_path)
    config = AutonomyConfig(automerge=True, continuous=True, review_wait_minutes=0, nightly_eval=False)
    svc, dev = BillingService(), FakeDeveloper()
    svc.recs = [rec("done1", T0 - timedelta(hours=1))]  # a finished epoch a dev cycle would pick up
    s = Scheduler(config, store, svc, FakeBot(), dev, None, eval_caps=EVAL_CAPS)

    assert await s.tick(T0) == "billing_paused"
    assert svc.probes == 1 and dev.runs == []
    assert [(x.degraded, x.config_name) for x in svc.submitted] == [(True, "grid-stability-001")]
    assert "credit balance" in store.status()["reason"]
    assert s.state.rotation_index == 0  # exploratory epochs do not take rotation slots

    svc.st["queue"]["running"] = "e1"
    await s.tick(T0 + timedelta(minutes=5))
    assert svc.probes == 1 and len(svc.submitted) == 1  # no probe before 10 minutes; queue busy

    svc.st["queue"]["running"] = None
    svc.recs.append(rec("e1", T0, outcome="error"))
    svc.recs[-1].spec.degraded = True
    svc.probe_ok = True
    assert await s.tick(T0 + timedelta(minutes=11)) == "running"
    assert svc.probes == 2
    assert [x.degraded for x in svc.submitted] == [True, False]  # resumed: the next epoch is a normal one
    assert dev.runs == ["done1"]  # dev cycles resume, and never on the degraded epoch


async def test_degraded_epochs_stop_at_their_daily_spend_cap_until_the_provider_is_back(tmp_path):
    """11 Dec 2026: exploratory open-model epochs cost $3-5 each and blocked without results."""
    store = AutonomyStore(tmp_path)
    config = AutonomyConfig(continuous=True, review_wait_minutes=0, nightly_eval=False, degraded_day_usd=10.0)
    svc = BillingService()
    s = Scheduler(config, store, svc, FakeBot(), FakeDeveloper(), None, eval_caps=EVAL_CAPS)

    def degraded(epoch_id, at, usd):
        r = rec(epoch_id, at, outcome="blocked")
        r.spec.degraded = True
        r.usage = [UsageLine(role="solver", model="kimi", input_tokens=1, output_tokens=1, cost_usd=usd)]
        return r

    yesterday = T0 - timedelta(days=1)
    svc.recs = [degraded("d0", yesterday, 9.0), degraded("d1", T0 - timedelta(hours=2), 4.9)]
    await s.tick(T0)
    assert [x.degraded for x in svc.submitted] == [True]  # $4.90 today; yesterday's $9 does not count
    svc.recs.append(degraded("d2", T0 - timedelta(hours=1), 5.2))
    await s.tick(T0 + timedelta(minutes=11))
    assert len(svc.submitted) == 1  # $10.10 today: held
    assert any("degraded/exploratory spend $10.10 of $10.00" in n for n in store.status()["notes"])
    svc.probe_ok = True
    await s.tick(T0 + timedelta(minutes=22))
    assert [x.degraded for x in svc.submitted] == [True, False]  # credit back: normal epochs resume
