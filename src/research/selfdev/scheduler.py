"""The autonomous loop (``research-scheduler``): timed research epochs, a dev cycle after each epoch,
merge-and-verify, automatic rollback, a weekly full eval, and the daily digest.

Each tick, in order:

1. Kill switch on: do nothing at all.
2. Verify merged self-dev changes. A merge the updater has not deployed in time, or whose first
   epoch on the new code regresses against the epoch before it, is reverted through a revert PR.
   Three rollbacks in a row open a human checkpoint and stop dev cycles and merges.
3. Merge green revert PRs (safety work continues while paused, never while killed).
4. Paused or disabled: stop here.
5. Poll self-dev PRs: once test and guard are green, request one CI eval run (the run-evals label)
   if the month's eval budget has room; merge when every required check is green and auto-merge
   is on; close on a failed gate. One change is in flight at a time, so a rollback always names the right commit.
6. Dev cycle: for the newest finished epoch, run the developer process, then open its PR.
7. Research epoch when due, if the queue is idle and the epoch, day, and month caps leave room.
8. Scheduled full eval at most once a week (budget permitting); a regression against the previous
   one rolls back the latest change.
Provider billing block (Anthropic out of credit, a spend limit, an exhausted quota): the service holds normal
epochs instead of burning them. The scheduler probes every ``billing_probe_minutes`` (one-token request,
through the service) and resumes when a probe succeeds; meanwhile it skips dev cycles, evals and graph jobs and
queues only degraded/exploratory epochs on the open models, inside the same caps, never ship candidates.

9. Graph job, on hosts that opt in with ``RESEARCH_GRAPH_SCHEDULE=1``: nightly concept extraction, rebuild
   and backup, and a free rebuild check every ``graph_crawl_check_minutes`` for papers the crawl added. The
   API runs the job with its own keys under config/graph-caps.toml; the scheduler only triggers it.

The scheduler holds no provider keys and runs no model. Spend goes through the service's ledger.

    research-scheduler --config config/autonomy.toml
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess  # noqa: S404 - fixed argv for the developer and eval processes
import sys
import tomllib
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field

from research.epoch import EpochRecord, EpochSpec
from research.evals import EvalReport, load_report, report_regressions, report_spend
from research.provider_errors import billing_message
from research.review_worker import FORBIDDEN_ENV
from research.selfdev.bot import Bot, BotError, GitBot, TrackedPR
from research.selfdev.control import AutonomyStore
from research.selfdev.models import CodeProposal, utcnow
from research.selfdev.regression import epoch_regressions
from research.spend import CONFIG_DIR, Caps, ledger_day

log = logging.getLogger("research.selfdev.scheduler")
# Checked after the scheduler pops its own three tokens, so any left over is a leak.
SCHEDULER_FORBIDDEN_ENV = (*FORBIDDEN_ENV, "RESEARCH_REVIEWER_TOKEN")
# A deploy restarts the API and the scheduler together; retry before reporting the service down.
SERVICE_ATTEMPTS = 4


class AutonomyConfig(BaseModel):
    enabled: bool = True
    tick_seconds: int = Field(default=60, ge=5)
    research_every_hours: float = Field(default=8.0, gt=0)
    # Continuous: the next epoch starts as soon as the queue is free; the dollar caps and the spend pace
    # (/status "pace") are the only brakes. research_every_hours applies only when this is off.
    continuous: bool = False
    dev_cycle_after_epoch: bool = True
    nightly_eval: bool = True
    nightly_eval_hour: int = Field(default=3, ge=0, le=23)
    nightly_eval_min_days: int = Field(default=7, ge=1)
    nightly_eval_cmd: list[str] = Field(default_factory=list)
    automerge: bool = False
    rotation: list[str] = Field(default_factory=list)
    max_consecutive_rollbacks: int = Field(default=3, ge=1)
    review_wait_minutes: float = 20
    merge_wait_hours: float = 12
    deploy_timeout_minutes: float = 30
    developer_timeout_minutes: float = 30
    graph_nightly: bool = False
    graph_nightly_hour: int = Field(default=2, ge=0, le=23)
    graph_crawl_check_minutes: float = Field(default=60, gt=0)
    billing_probe_minutes: float = Field(default=10, gt=0)
    degraded_epochs: bool = True  # exploratory open-model epochs while a provider is blocked for billing
    # What degraded epochs may spend per ledger (ET) day; past it the queue holds until the provider is back.
    # Checked before each start, so the last epoch of a day can run past it by up to one epoch cap.
    degraded_day_usd: float = Field(default=10.0, ge=0)

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "autonomy.toml") -> AutonomyConfig:
        return cls.model_validate(tomllib.loads(path.read_text()))


class MergedChange(BaseModel):
    number: int
    epoch_id: str
    merge_sha: str
    title: str = ""
    files: list[str] = Field(default_factory=list)
    merged_at: datetime = Field(default_factory=utcnow)
    deployed_at: datetime | None = None
    verified: bool = False
    rolled_back: bool = False


class SchedulerState(BaseModel):
    last_epoch_at: datetime | None = None
    last_submitted: str | None = None
    rotation_index: int = 0
    focus_index: dict[str, int] = Field(default_factory=dict)  # config name -> agenda sub-questions run so far
    requeued: list[str] = Field(default_factory=list)  # parked epochs already requeued
    events_seen: dict[str, str] = Field(default_factory=dict)  # "core:<corpus>" / "pack:<corpus>" -> last value
    events_seeded: bool = False  # the first tick records the current events without firing them
    priority: list[str] = Field(default_factory=list)  # corpora whose topic takes the next epoch (events)
    dev_done: list[str] = Field(default_factory=list)
    open_prs: list[TrackedPR] = Field(default_factory=list)
    merged: list[MergedChange] = Field(default_factory=list)
    consecutive_rollbacks: int = 0
    last_nightly: date | None = None
    eval_spend: dict[str, float] = Field(default_factory=dict)  # "YYYY-MM" -> USD (CI runs at worst case)
    last_graph_nightly: date | None = None
    last_graph_check: datetime | None = None
    graph_digested: str | None = None  # job id of the last graph job written to the digest
    last_error: str | None = None
    last_billing_probe: datetime | None = None
    billing_digested: str | None = None  # "<provider>@<since>" blocks already written to the digest
    notes: list[str] = Field(default_factory=list)


class Service(Protocol):
    async def status(self) -> dict[str, Any]: ...
    async def presets(self) -> list[dict[str, Any]]: ...
    async def submit(self, spec: EpochSpec) -> str: ...
    async def records(self, limit: int = 50) -> list[EpochRecord]: ...
    async def graph_job(self, *, concepts: bool) -> dict[str, Any]: ...
    async def probe_billing(self) -> dict[str, Any]: ...


class DevRunner(Protocol):
    async def run(self, epoch_id: str) -> CodeProposal | None: ...


class EvalRunner(Protocol):
    async def run(self, out: Path) -> EvalReport | None: ...


class HttpService:
    def __init__(self, base_url: str, token: str, *, client: httpx.AsyncClient | None = None) -> None:
        self._client = client or httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=60)
        self._headers = {"Authorization": f"Bearer {token}"}

    async def _get(self, path: str) -> Any:
        resp = await self._client.get(path, headers=self._headers)
        resp.raise_for_status()
        return resp.json()

    async def status(self) -> dict[str, Any]:
        return await self._get("/status")

    async def presets(self) -> list[dict[str, Any]]:
        return await self._get("/epoch-configs")

    async def submit(self, spec: EpochSpec) -> str:
        resp = await self._client.post("/epochs", headers=self._headers, json=spec.model_dump(mode="json"))
        resp.raise_for_status()
        return resp.json()["epoch_id"]

    async def records(self, limit: int = 50) -> list[EpochRecord]:
        summaries = await self._get(f"/epochs?limit={limit}")
        return [EpochRecord.model_validate(await self._get(f"/epochs/{s['epoch_id']}")) for s in summaries]


    async def graph_job(self, *, concepts: bool) -> dict[str, Any]:
        r = await self._client.post("/graph/jobs", headers=self._headers, json={"concepts": concepts})
        r.raise_for_status()
        return r.json()

    async def probe_billing(self) -> dict[str, Any]:
        r = await self._client.post("/providers/billing/probe", headers=self._headers)
        r.raise_for_status()
        return r.json()


class SubprocessDeveloper:
    """Runs ``research.selfdev.developer`` with only its own token in the environment."""

    def __init__(self, repo: Path, state_dir: Path, token: str, service_url: str, timeout_s: float) -> None:
        self.repo, self.out = repo, state_dir / "selfdev" / "proposals"
        self.records, self.timeout_s = state_dir / "records", timeout_s
        self._env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"),  # noqa: S108
                     "RESEARCH_DEVELOPER_TOKEN": token, "RESEARCH_SERVICE_URL": service_url}

    async def run(self, epoch_id: str) -> CodeProposal | None:
        argv = [sys.executable, "-m", "research.selfdev.developer", "--epoch", epoch_id, "--records",
                str(self.records), "--reviews", str(self.repo / "reviews"), "--repo", str(self.repo),
                "--out", str(self.out)]
        proc = await asyncio.to_thread(subprocess.run, argv, cwd=self.repo, env=self._env,  # noqa: S603
                                       capture_output=True, text=True, timeout=self.timeout_s)
        if proc.returncode != 0:
            raise RuntimeError(f"developer exited {proc.returncode}: {proc.stderr.strip()[-500:]}")
        path = self.out / f"{epoch_id}.json"
        return CodeProposal.model_validate_json(path.read_text()) if path.exists() else None


class SubprocessEvals:
    """Runs the configured eval command; ``{out}`` in the argv is replaced by the report path."""

    def __init__(self, argv: list[str], cwd: Path, timeout_s: float = 6 * 3600) -> None:
        self.argv, self.cwd, self.timeout_s = argv, cwd, timeout_s

    def _run(self, out: Path) -> EvalReport:
        argv = [os.path.expanduser(a.replace("{out}", str(out))) for a in self.argv]
        proc = subprocess.run(argv, cwd=self.cwd, capture_output=True, text=True, timeout=self.timeout_s)  # noqa: S603
        if not out.exists():
            raise RuntimeError(f"eval command wrote no report (exit {proc.returncode}): {proc.stderr[-500:]}")
        return load_report(out)

    async def run(self, out: Path) -> EvalReport | None:
        return await asyncio.to_thread(self._run, out) if self.argv else None


class Scheduler:
    def __init__(self, config: AutonomyConfig, store: AutonomyStore, service: Service, bot: Bot,
                 developer: DevRunner, evals: EvalRunner | None = None, *, reviews: Path | None = None,
                 eval_caps: Caps | None = None, graph_schedule: bool = False) -> None:
        self.config, self.store, self.service, self.bot = config, store, service, bot
        self.developer, self.evals, self.reviews = developer, evals, reviews
        self.eval_caps = eval_caps
        self.graph_schedule = graph_schedule and config.graph_nightly
        self.state_path = store.root / "scheduler.json"
        self.service_retry_s = 3.0
        self.state = (SchedulerState.model_validate_json(self.state_path.read_text())
                      if self.state_path.exists() else SchedulerState())
        self._notes: list[str] = []

    # -- helpers -----------------------------------------------------------------------------------

    def _save(self) -> None:
        self.store.root.mkdir(parents=True, exist_ok=True)
        self.state.dev_done = self.state.dev_done[-200:]
        self.state.merged = self.state.merged[-50:]
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(self.state.model_dump_json(indent=1))
        tmp.replace(self.state_path)

    def _digest(self, text: str, now: datetime) -> None:
        log.info(text)
        self.store.append_digest(text, now)

    def _note(self, text: str) -> None:
        self._notes.append(text)

    @property
    def halted_by_rollbacks(self) -> bool:
        return bool(self.store.open_checkpoints("rollbacks"))

    @property
    def automerge(self) -> bool:
        return self.config.automerge and self.bot.can_push and not self.halted_by_rollbacks

    @property
    def eval_run_usd(self) -> float:
        """Worst case for one full eval run: every epoch at the eval epoch cap, bounded by the day cap."""
        c = self.eval_caps
        if c is None:
            return 0.0
        return min(c.day_usd, c.epochs_per_day * c.epoch_usd) if c.epochs_per_day is not None else c.day_usd

    def _eval_budget_left(self, now: datetime) -> float:
        c = self.eval_caps
        if c is None or not c.confirmed:
            return 0.0
        return c.month_usd - self.state.eval_spend.get(now.strftime("%Y-%m"), 0.0)

    def _charge_evals(self, now: datetime, usd: float) -> None:
        month = now.strftime("%Y-%m")
        self.state.eval_spend[month] = round(self.state.eval_spend.get(month, 0.0) + usd, 4)

    def _latest_eval_report(self) -> Path | None:
        reports = sorted((self.store.root / "evals").glob("*.json"))
        return reports[-1] if reports else None

    def _unverified(self) -> list[MergedChange]:
        return [m for m in self.state.merged if not m.verified and not m.rolled_back]

    # -- tick ----------------------------------------------------------------------------------------

    async def tick(self, now: datetime | None = None) -> str:
        now = now or utcnow()
        self._notes = []
        ctl = self.store.control()
        if ctl.killed:
            return self._finish(now, "killed", ctl.reason)
        if self.state.consecutive_rollbacks >= self.config.max_consecutive_rollbacks and not self.halted_by_rollbacks:
            self.state.consecutive_rollbacks = 0  # Illya resolved the checkpoint on the dashboard
        for attempt in range(SERVICE_ATTEMPTS):
            try:
                status = await self.service.status()
                records = await self.service.records(50)
                break
            except Exception as exc:  # noqa: BLE001 - the service may be restarting after a deploy
                if attempt + 1 < SERVICE_ATTEMPTS:
                    await asyncio.sleep(self.service_retry_s)
                    continue
                self.state.last_error = f"service unreachable: {type(exc).__name__}: {exc}"[:500]
                return self._finish(now, "waiting", self.state.last_error)
        if self.state.last_error and self.state.last_error.startswith("service unreachable"):
            self.state.last_error = None  # cleared here too, since paused and disabled ticks return early
        degraded_today = degraded_spend(records, now)
        records = [r for r in records if not r.spec.degraded]  # exploratory epochs never judge a merge
        try:
            blocked = await self._billing(now, status)
            await self._verify_merges(now, records)
            await self._poll_prs(now, reverts=True)
            if ctl.paused or not self.config.enabled:
                return self._finish(now, "paused" if ctl.paused else "disabled", ctl.reason)
            await self._poll_prs(now, reverts=False)
            if blocked:
                if self.config.degraded_epochs and "modal" not in blocked:
                    if degraded_today >= self.config.degraded_day_usd:
                        self._note(f"degraded/exploratory spend ${degraded_today:.2f} of "
                                   f"${self.config.degraded_day_usd:.2f} today; holding until the provider is back")
                    else:
                        await self._maybe_epoch(now, status, records, degraded=True)
                self.state.last_error = None
                return self._finish(now, "billing_paused", "provider billing: " + "; ".join(
                    f"{p} since {b.get('since')}: {b.get('error')}" for p, b in sorted(blocked.items()))[:500])
            await self._dev_cycle(now, status, records)
            await self._maybe_epoch(now, status, records)
            await self._maybe_nightly(now)
            await self._maybe_graph(now)
            self.state.last_error = None
        except Exception as exc:  # noqa: BLE001 - keep looping; the error is on the dashboard and in the digest
            self.state.last_error = f"{type(exc).__name__}: {exc}"[:500]
            self._digest(f"scheduler error: {self.state.last_error}", now)
        return self._finish(now, "running", "")

    def _finish(self, now: datetime, state: str, reason: str) -> str:
        self._save()
        due = (self.state.last_epoch_at + timedelta(hours=self.config.research_every_hours)
               if self.state.last_epoch_at else now)
        self.store.write_status({
            "at": now.isoformat(), "state": state, "reason": reason, "next_epoch_due": due.isoformat(),
            "last_submitted": self.state.last_submitted,
            "open_prs": [p.model_dump(mode="json") for p in self.state.open_prs],
            "unverified_merges": [m.model_dump(mode="json") for m in self._unverified()],
            "consecutive_rollbacks": self.state.consecutive_rollbacks,
            "automerge": {"config": self.config.automerge, "token": self.bot.can_push, "active": self.automerge},
            "schedule": {"research_every_hours": self.config.research_every_hours,
                         "dev_cycle_after_epoch": self.config.dev_cycle_after_epoch,
                         "nightly_eval_hour": self.config.nightly_eval_hour if self.config.nightly_eval else None},
            "last_nightly": self.state.last_nightly.isoformat() if self.state.last_nightly else None,
            "graph": {"scheduled": self.graph_schedule,
                      "nightly_hour": self.config.graph_nightly_hour if self.graph_schedule else None,
                      "last_nightly": self.state.last_graph_nightly.isoformat() if self.state.last_graph_nightly
                      else None,
                      "last_check": self.state.last_graph_check.isoformat() if self.state.last_graph_check else None},
            "eval_budget": {"month_usd": self.eval_caps.month_usd if self.eval_caps else 0.0,
                            "spent_usd": self.state.eval_spend.get(now.strftime("%Y-%m"), 0.0),
                            "run_worst_case_usd": self.eval_run_usd},
            "last_error": self.state.last_error, "notes": self._notes,
        })
        return state

    # -- provider billing ------------------------------------------------------------------------------

    async def _billing(self, now: datetime, status: dict[str, Any]) -> dict[str, Any]:
        """The providers still blocked for billing, after a probe when one is due."""
        blocked: dict[str, Any] = (status.get("provider_billing") or {}).get("blocked") or {}
        if not blocked:
            return {}
        for provider, block in blocked.items():
            key = f"{provider}@{block.get('since')}"
            if key != self.state.billing_digested:
                self.state.billing_digested = key
                self._digest(f"provider billing block: {provider} since {block.get('since')} ({block.get('error')}); "
                             "normal epochs are held, exploratory open-model epochs only", now)
        last = self.state.last_billing_probe
        if last is not None and now - last < timedelta(minutes=self.config.billing_probe_minutes):
            due = last + timedelta(minutes=self.config.billing_probe_minutes)
            self._note(f"provider billing blocked; next probe after {due:%H:%M} UTC")
            return blocked
        self.state.last_billing_probe = now
        reply = await self.service.probe_billing()
        still = (reply.get("provider_billing") or {}).get("blocked") or {}
        if not still:
            self._digest(f"provider billing cleared by probe; resumed, {reply.get('released', 0)} held epoch(s) "
                         "released", now)
            status["provider_billing"] = reply.get("provider_billing") or {"blocked": {}}
        else:
            self._note(f"billing probe failed: {reply.get('results')}")
        return still

    # -- 2. verify and roll back ---------------------------------------------------------------------

    async def _verify_merges(self, now: datetime, records: list[EpochRecord]) -> None:
        for m in self._unverified():
            if m.deployed_at is None:
                if self.bot.deployed(m.merge_sha):
                    m.deployed_at = now
                    self._digest(f"deployed #{m.number} ({m.merge_sha[:12]})", now)
                elif now - m.merged_at > timedelta(minutes=self.config.deploy_timeout_minutes):
                    await self._rollback(m, now, f"not deployed within {self.config.deploy_timeout_minutes:.0f} "
                                                 "minutes (the updater's tests may have failed)")
                continue
            # An epoch the provider refused for billing says nothing about the merged code: wait for the next one.
            after = sorted((r for r in records if r.started_at >= m.deployed_at and r.outcome is not None
                            and not billing_message(r.error or "")), key=lambda r: r.started_at)
            if not after:
                continue
            candidate = after[0]
            baseline = self._baseline(records, candidate, m)
            reasons = epoch_regressions(baseline, candidate) if baseline else (
                [f"epoch {candidate.epoch_id} errored"] if candidate.outcome == "error" else [])
            if reasons:
                await self._rollback(m, now, "; ".join(reasons))
            else:
                m.verified = True
                self.state.consecutive_rollbacks = 0
                self._digest(f"verified #{m.number} on epoch {candidate.epoch_id} ({candidate.outcome})", now)

    @staticmethod
    def _baseline(records: list[EpochRecord], candidate: EpochRecord, m: MergedChange) -> EpochRecord | None:
        before = sorted((r for r in records if r.started_at < m.merged_at and r.outcome is not None),
                        key=lambda r: r.started_at, reverse=True)
        same = [r for r in before if r.spec.phenomenon == candidate.spec.phenomenon]
        trigger = [r for r in before if r.epoch_id == m.epoch_id]
        return (same or trigger or before or [None])[0]

    async def _rollback(self, m: MergedChange, now: datetime, reason: str) -> None:
        m.rolled_back = True
        self.state.consecutive_rollbacks += 1
        try:
            pr = await self.bot.revert(m.merge_sha, m.epoch_id, reason)
            self.state.open_prs.append(pr)
            self._digest(f"rolling back #{m.number} \"{m.title}\" ({m.merge_sha[:12]}): {reason}; revert {pr.url}", now)
        except BotError as exc:
            self.store.set_control(paused=True, reason=f"rollback of {m.merge_sha[:12]} failed: {exc}")
            self.store.add_checkpoint("rollbacks", f"automatic revert of {m.merge_sha} failed ({exc}); "
                                      f"reason for rollback: {reason}. The loop is paused.", ref=m.merge_sha)
            self._digest(f"rollback of #{m.number} FAILED ({exc}); loop paused for Illya", now)
            return
        if self.state.consecutive_rollbacks >= self.config.max_consecutive_rollbacks:
            self.store.add_checkpoint(
                "rollbacks", f"{self.state.consecutive_rollbacks} consecutive self-dev rollbacks; dev cycles and "
                "auto-merge are stopped until this is resolved on the dashboard", ref="consecutive")
            self._digest(f"{self.state.consecutive_rollbacks} consecutive rollbacks: human checkpoint opened", now)

    # -- 3 and 5. pull requests ----------------------------------------------------------------------

    async def _poll_prs(self, now: datetime, *, reverts: bool) -> None:
        if not self.bot.can_push:
            return
        for pr in [p for p in self.state.open_prs if p.revert == reverts]:
            st = await self.bot.status(pr)
            if st.state == "merged":
                self.state.open_prs.remove(pr)
                if not pr.revert and st.merge_sha:
                    self.state.merged.append(MergedChange(number=pr.number, epoch_id=pr.epoch_id,
                                                          merge_sha=st.merge_sha, title=pr.title, files=pr.files))
                self._digest(f"#{pr.number} merged outside the scheduler: {pr.title}", now)
            elif st.state == "closed":
                self.state.open_prs.remove(pr)
                self._digest(f"#{pr.number} closed: {pr.title}", now)
            elif st.state == "failed":
                await self._failed(pr, st.detail, st.guard_failed, now)
            elif st.state == "needs_evals":
                await self._request_evals(pr, now)
            elif st.state == "green":
                await self._green(pr, now)
            elif now - pr.opened_at > timedelta(hours=self.config.merge_wait_hours):
                await self.bot.close(pr, f"checks did not finish in {self.config.merge_wait_hours:.0f} h ({st.detail})")
                self.state.open_prs.remove(pr)
                self._digest(f"#{pr.number} closed: checks never finished ({st.detail})", now)
            else:
                self._note(f"#{pr.number} {st.detail}")

    async def _request_evals(self, pr: TrackedPR, now: datetime) -> None:
        cost = self.eval_run_usd
        if cost <= 0 or self._eval_budget_left(now) < cost:
            self._note(f"#{pr.number} waits for eval budget: ${self._eval_budget_left(now):.2f} left this month, "
                       f"a run can cost ${cost:.2f} (config/eval-caps.toml)")
            return
        latest = self._latest_eval_report()
        baseline = load_report(latest).model_dump_json() if latest else None
        await self.bot.request_evals(pr, baseline)
        pr.evals_requested = True
        self._charge_evals(now, cost)
        self._digest(f"requested evals on #{pr.number} (up to ${cost:.2f} of the monthly eval budget)", now)

    async def _failed(self, pr: TrackedPR, detail: str, guard_failed: bool, now: datetime) -> None:
        if pr.revert:
            self.store.set_control(paused=True, reason=f"revert PR #{pr.number} failed: {detail}")
            self.store.add_checkpoint("rollbacks", f"revert PR {pr.url} failed ({detail}); the loop is paused",
                                      ref=pr.reverts_sha or str(pr.number))
            self._digest(f"revert #{pr.number} failed ({detail}); loop paused for Illya", now)
            return
        if guard_failed:
            self.store.add_checkpoint("protected_core", f"{pr.url} failed the allowlist guard; left open for review",
                                      ref=str(pr.number))
            self.state.open_prs.remove(pr)
            self._digest(f"#{pr.number} failed the guard; left open as a human checkpoint", now)
            return
        await self.bot.close(pr, detail)
        self.state.open_prs.remove(pr)
        self._digest(f"#{pr.number} not adopted: {detail}", now)

    async def _green(self, pr: TrackedPR, now: datetime) -> None:
        if not pr.revert and not self.automerge:
            self._note(f"#{pr.number} is green; auto-merge is off, waiting for Illya")
            return
        sha = await self.bot.merge(pr)
        self.state.open_prs.remove(pr)
        if pr.revert:
            self._digest(f"merged revert #{pr.number} of {(pr.reverts_sha or '')[:12]}", now)
            return
        self.state.merged.append(MergedChange(number=pr.number, epoch_id=pr.epoch_id, merge_sha=sha,
                                              title=pr.title, files=pr.files, merged_at=now))
        self._digest(f"merged #{pr.number} \"{pr.title}\" ({sha[:12]}); files: {', '.join(pr.files)}", now)

    # -- 6. dev cycle --------------------------------------------------------------------------------

    async def _dev_cycle(self, now: datetime, status: dict[str, Any], records: list[EpochRecord]) -> None:
        if not self.config.dev_cycle_after_epoch or self.halted_by_rollbacks:
            return
        if self.state.open_prs or self._unverified():
            return
        finished = sorted((r for r in records if r.outcome not in (None, "budget") and r.finished_at),
                          key=lambda r: r.started_at, reverse=True)
        if not finished or finished[0].epoch_id in self.state.dev_done:
            return
        record = finished[0]
        if not self._has_room(status):
            self._note("dev cycle waits: day or month spend cap reached, or no provider keys")
            return
        assert record.finished_at is not None
        if not self._review_ready(record) and now - record.finished_at < timedelta(
                minutes=self.config.review_wait_minutes):
            self._note(f"dev cycle waits for the review of {record.epoch_id}")
            return
        self.state.dev_done.append(record.epoch_id)
        proposal = await self.developer.run(record.epoch_id)
        if proposal is None:
            self._digest(f"dev cycle for {record.epoch_id}: developer wrote no proposal", now)
            return
        for cp in proposal.checkpoints:
            self.store.add_checkpoint(cp.kind, cp.detail, ref=f"{record.epoch_id}:{cp.kind}")
        if not proposal.actionable:
            why = "; ".join(proposal.rejected[:3]) or proposal.rationale[:200]
            self._digest(f"dev cycle for {record.epoch_id}: no change proposed ({why})", now)
            return
        if not self.bot.can_push:
            self._digest(f"dev cycle for {record.epoch_id}: proposal \"{proposal.summary}\" saved; no GitHub token, "
                         "so no PR was opened", now)
            return
        pr = await self.bot.open_pr(proposal)
        self.state.open_prs.append(pr)
        self._digest(f"opened #{pr.number} \"{proposal.summary}\" from epoch {record.epoch_id}: {pr.url}", now)

    def _review_ready(self, record: EpochRecord) -> bool:
        return self.reviews is not None and (self.reviews / f"{record.epoch_id}.json").exists()

    @staticmethod
    def _has_room(status: dict[str, Any]) -> bool:
        caps, spend = status.get("caps", {}), status.get("spend", {})
        return (bool(status.get("providers")) and caps.get("confirmed", False) and status.get("prices_confirmed", False)
                and spend.get("day_usd", 0) < caps.get("day_usd", 0)
                and spend.get("month_usd", 0) < caps.get("month_usd", 0))

    # -- 7. research epoch ---------------------------------------------------------------------------

    def _collect_events(self, status: dict[str, Any], now: datetime) -> None:
        """A topic's core crawl finishing, or its reference pack being (re)ingested, gives that topic the next
        epoch. The first tick only records the current state, so a restart never fires old events."""
        current = {f"core:{c}": "complete" for c, p in (status.get("core_crawl") or {}).items() if p.get("complete")}
        current |= {f"pack:{c}": str(at) for c, at in (status.get("packs") or {}).items()}
        if self.state.events_seeded:
            for key, value in current.items():
                if self.state.events_seen.get(key) != value:
                    corpus = key.split(":", 1)[1]
                    if corpus not in self.state.priority:
                        self.state.priority.append(corpus)
                    self._digest(f"event {key} ({value}): the {corpus} topic takes the next epoch", now)
        self.state.events_seen = current
        self.state.events_seeded = True

    async def _maybe_epoch(self, now: datetime, status: dict[str, Any], records: list[EpochRecord], *,
                           degraded: bool = False) -> None:
        self._collect_events(status, now)
        if not self.config.continuous and not self.state.priority and self.state.last_epoch_at and \
                now - self.state.last_epoch_at < timedelta(hours=self.config.research_every_hours):
            return
        queue = status.get("queue", {})
        if queue.get("running") or queue.get("queued") or queue.get("paused"):
            self._note("epoch due; the queue is busy or paused")
            return
        per_day = status.get("caps", {}).get("epochs_per_day")
        if per_day is not None and status.get("epochs_today", 0) >= per_day:
            self._note("epoch due; epochs-per-day cap reached")
            return
        if not self._has_room(status):
            self._note("epoch due; spend cap reached, caps unconfirmed, or no provider keys")
            return
        pace = status.get("pace") or {}
        if pace and not pace.get("can_start", True):
            self._note(f"epoch due; paused until {pace.get('next_start')}: {pace.get('reason')}")
            return
        if any(m.deployed_at is None for m in self._unverified()):
            self._note("epoch due; waiting for the updater to deploy the last merge")
            return
        presets = await self.service.presets()
        if self.config.rotation:
            by_name = {p["name"]: p for p in presets}
            presets = [by_name[n] for n in self.config.rotation if n in by_name]
        if not presets:
            self._note("epoch due; no epoch configs to run")
            return
        # The slot's config runs if its start gate passes; otherwise the next ready config in the rotation takes
        # the slot, and the rotation still advances by one, so a config's share never grows past its slots.
        slot = self.state.rotation_index % len(presets)
        paused = {p["config_name"]: p for p in status.get("paused_topics") or []}
        for name, p in paused.items():
            self._note(f"topic paused: {p['failing']} failing ({name}, {len(p['epochs'])} epochs in a row); "
                       f"resumes after a deploy or at {p['until']}")
        ready = [presets[(slot + i) % len(presets)] for i in range(len(presets))
                 if presets[(slot + i) % len(presets)].get("ready", True)
                 and presets[(slot + i) % len(presets)]["name"] not in paused]
        if not ready:
            self._note("epoch due; no epoch config passes its start gate or every topic is paused")
            return
        preset, skipped = ready[0], presets[slot]
        event = None
        while self.state.priority and event is None:
            corpus = self.state.priority.pop(0)
            event = next((p for p in ready if p.get("corpus") == corpus), None)
        if event is not None:
            preset = event  # an event's epoch does not use a rotation slot
        elif preset is not skipped:
            why = (f"topic paused: {paused[skipped['name']]['failing']} failing" if skipped["name"] in paused
                   else skipped.get("ready_reason") or "start gate")
            self._note(f"{skipped['name']} not ready ({why}); {preset['name']} takes the slot")
        phenomena = preset.get("phenomena") or []
        focus = self.state.focus_index.get(preset["name"], 0)
        phenomenon = phenomena[focus % len(phenomena)] if phenomena else preset["phenomenon"]
        if degraded:
            # Exploratory: the rotation and the agenda do not advance, so the real epochs resume where they stopped.
            if event is not None:
                self.state.priority.insert(0, event["corpus"])
            epoch_id = await self.service.submit(EpochSpec(corpus=preset["corpus"], phenomenon=phenomenon,
                                                           config_name=preset["name"], degraded=True))
            self.state.last_epoch_at, self.state.last_submitted = now, epoch_id
            self._digest(f"queued degraded/exploratory epoch {epoch_id} ({preset['name']}; open models only)", now)
            return
        parked = self._parked_ready(preset, status, records)
        if parked is not None:
            phenomenon = parked.spec.phenomenon
        epoch_id = await self.service.submit(EpochSpec(corpus=preset["corpus"], phenomenon=phenomenon,
                                                       config_name=preset["name"]))
        if event is None:
            self.state.rotation_index += 1
        self.state.last_epoch_at, self.state.last_submitted = now, epoch_id
        if parked is not None:
            self.state.requeued = [*self.state.requeued, parked.epoch_id][-200:]
            self._digest(f"queued epoch {epoch_id} ({preset['name']}): requeued parked epoch {parked.epoch_id} "
                         "now that the core crawl is complete", now)
            return
        if phenomena:
            self.state.focus_index[preset["name"]] = focus + 1
        which = f", sub-question {focus % len(phenomena) + 1} of {len(phenomena)}" if phenomena else ""
        self._digest(f"queued epoch {epoch_id} ({preset['name']}{which})", now)

    def _parked_ready(self, preset: dict[str, Any], status: dict[str, Any],
                      records: list[EpochRecord]) -> EpochRecord | None:
        """The oldest epoch of this config whose kill was parked for an incomplete core crawl, once that crawl is
        complete. It takes this config's slot, so requeues never change the topics' shares."""
        if not status.get("core_crawl", {}).get(preset["corpus"], {}).get("complete"):
            return None
        parked = [r for r in records if r.spec.config_name == preset["name"] and r.epoch_id not in self.state.requeued
                  and r.lab is not None and r.lab.decision is not None and r.lab.decision.decision == "parked"]
        return min(parked, key=lambda r: r.started_at) if parked else None

    # -- 8. nightly eval -----------------------------------------------------------------------------

    async def _maybe_nightly(self, now: datetime) -> None:
        if not self.config.nightly_eval or self.evals is None:
            return
        local = now.astimezone()
        if local.hour != self.config.nightly_eval_hour:
            return
        last = self.state.last_nightly
        if last is not None and (local.date() - last).days < self.config.nightly_eval_min_days:
            return
        if self._eval_budget_left(now) < self.eval_run_usd or self.eval_run_usd <= 0:
            self._note("scheduled eval skipped: not enough eval budget left this month")
            return
        self.state.last_nightly = local.date()
        evals_dir = self.store.root / "evals"
        evals_dir.mkdir(parents=True, exist_ok=True)
        previous = sorted(evals_dir.glob("*.json"))
        out = evals_dir / f"{local.date().isoformat()}.json"
        report = await self.evals.run(out)
        if report is None:
            return
        spent = report_spend(out) if out.exists() else self.eval_run_usd
        self._charge_evals(now, spent)
        self._digest(f"weekly eval (${spent:.2f}): {json.dumps(report.summary())}", now)
        if not previous:
            return
        reasons = report_regressions(load_report(previous[-1]), report)
        if not reasons:
            return
        since = [m for m in self.state.merged if not m.rolled_back and last is not None
                 and m.merged_at.astimezone().date() >= last]
        if since:
            await self._rollback(since[-1], now, "weekly eval regressed: " + "; ".join(reasons))
        else:
            self._digest("weekly eval regressed with no self-dev change since the last run: " + "; ".join(reasons),
                         now)


    # -- 9. graph job ---------------------------------------------------------------------------------

    async def _maybe_graph(self, now: datetime) -> None:
        if not self.graph_schedule:
            return
        local = now.astimezone()
        nightly = local.hour == self.config.graph_nightly_hour and self.state.last_graph_nightly != local.date()
        last = self.state.last_graph_check
        due = last is None or now - last >= timedelta(minutes=self.config.graph_crawl_check_minutes)
        if not nightly and not due:
            return
        self.state.last_graph_check = now
        if nightly:
            self.state.last_graph_nightly = local.date()
        reply = await self.service.graph_job(concepts=nightly)
        previous = reply.get("previous") or {}
        if previous.get("job_id") and previous["job_id"] != self.state.graph_digested \
                and previous.get("status") in ("done", "failed"):
            self.state.graph_digested = previous["job_id"]
            self._digest(_graph_line(previous), now)
        if nightly:
            self._digest(f"graph nightly started ({reply.get('started', {}).get('status', '?')})", now)


def degraded_spend(records: list[EpochRecord], now: datetime) -> float:
    """What degraded/exploratory epochs started on ``now``'s ledger (ET) day have spent."""
    day = ledger_day(now)
    return sum(u.cost_usd for r in records if r.spec.degraded and ledger_day(r.started_at) == day for u in r.usage)


def _graph_line(job: dict[str, Any]) -> str:
    parts = [f"graph job {job.get('job_id')}: {job.get('status')}"]
    if job.get("reason"):
        parts.append(str(job["reason"]))
    if c := job.get("concepts"):
        parts.append(f"concepts +{c.get('extracted', 0)} (${c.get('spend_usd', 0):.2f})"
                     + (f", stopped: {c['stopped']}" if c.get("stopped") else ""))
        if a := c.get("audit"):
            parts.append(f"spot-check {a.get('precision', 0):.0%} on {a.get('sample', 0)} "
                         f"({'pass' if a.get('passed') else 'FAIL'})")
    if b := job.get("build"):
        parts.append(f"build {b.get('build_id')}: {b.get('in_corpus')} papers, {b.get('concepts')} concepts")
    return "; ".join(parts)


def assert_clean_environment(env: dict[str, str] | None = None) -> None:
    env = dict(os.environ) if env is None else env
    found = sorted(n for n in SCHEDULER_FORBIDDEN_ENV if env.get(n))
    if found:
        raise SystemExit(f"scheduler must not hold these credentials: {', '.join(found)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "autonomy.toml")
    parser.add_argument("--state", type=Path, default=Path(os.environ.get("RESEARCH_STATE_DIR", "state")))
    parser.add_argument("--repo", type=Path, default=Path(os.environ.get("RESEARCH_REPO_DIR", ".")))
    parser.add_argument("--once", action="store_true", help="run one tick and exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    api_token = os.environ.pop("RESEARCH_API_TOKEN", "")
    dev_token = os.environ.pop("RESEARCH_DEVELOPER_TOKEN", "")
    gh_token = os.environ.pop("RESEARCH_BOT_GITHUB_TOKEN", "") or None
    assert_clean_environment()
    if not api_token or not dev_token:
        raise SystemExit("RESEARCH_API_TOKEN and RESEARCH_DEVELOPER_TOKEN are required")
    config = AutonomyConfig.load(args.config)
    url = os.environ.get("RESEARCH_SERVICE_URL", "http://127.0.0.1:8710")
    repo = args.repo.resolve()
    state = args.state.resolve()
    scheduler = Scheduler(
        config, AutonomyStore(state), HttpService(url, api_token),
        GitBot(repo, state / "selfdev" / "worktrees",
               os.environ.get("RESEARCH_GITHUB_REPO", "illyanyc/alpha-intertia-tech-research"), gh_token),
        SubprocessDeveloper(repo, state, dev_token, url, config.developer_timeout_minutes * 60),
        SubprocessEvals(config.nightly_eval_cmd, repo),
        reviews=repo / "reviews",
        eval_caps=Caps.load(CONFIG_DIR / "eval-caps.toml"),
        graph_schedule=os.environ.get("RESEARCH_GRAPH_SCHEDULE", "") in ("1", "true", "yes"),
    )

    async def loop() -> None:
        while True:
            log.info("tick: %s", await scheduler.tick(datetime.now(UTC)))
            if args.once:
                return
            await asyncio.sleep(config.tick_seconds)

    asyncio.run(loop())


if __name__ == "__main__":
    main()
