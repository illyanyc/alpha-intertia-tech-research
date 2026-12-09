"""The PR bot: turns a ``CodeProposal`` into a ``selfdev/`` branch and pull request, reads the PR's
checks, merges (squash) when the scheduler says so, and opens revert PRs. It runs no model and no
proposal code. It needs a fine-grained GitHub token (contents and pull requests, no workflows) in
``RESEARCH_BOT_GITHUB_TOKEN``; without one it does nothing and says so.

The token reaches git through ``GIT_CONFIG_*`` environment entries, never argv or a remote URL.
"""

from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess  # noqa: S404 - git only, fixed argv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, Field

from research.selfdev.guard import REVERT_PREFIX, evaluate, parse_unified_diff
from research.selfdev.models import CodeProposal, utcnow

PRState = Literal["pending", "needs_evals", "green", "failed", "merged", "closed"]
EVALS_LABEL = "run-evals"
BASELINE_MARKER = "<!-- selfdev-eval-baseline -->"
FAILED = {"failure", "cancelled", "timed_out", "action_required", "startup_failure", "stale"}
REQUIRED = ("test", "guard", "evals")
REQUIRED_REVERT = ("test", "guard")
BOT_NAME = "research-bot"
BOT_EMAIL = "research-bot@users.noreply.github.com"
_SHA = re.compile(r"^[0-9a-f]{7,40}$")


class TrackedPR(BaseModel):
    number: int
    url: str
    branch: str
    epoch_id: str
    head_sha: str
    title: str = ""
    opened_at: datetime = Field(default_factory=utcnow)
    revert: bool = False
    reverts_sha: str | None = None
    files: list[str] = Field(default_factory=list)
    evals_requested: bool = False


@dataclass
class PRStatus:
    state: PRState
    detail: str = ""
    merge_sha: str | None = None
    guard_failed: bool = False


class Bot(Protocol):
    @property
    def can_push(self) -> bool: ...
    async def open_pr(self, proposal: CodeProposal) -> TrackedPR: ...
    async def status(self, pr: TrackedPR) -> PRStatus: ...
    async def merge(self, pr: TrackedPR) -> str: ...
    async def close(self, pr: TrackedPR, reason: str) -> None: ...
    async def request_evals(self, pr: TrackedPR, baseline: str | None) -> None: ...
    async def revert(self, merge_sha: str, epoch_id: str, reason: str) -> TrackedPR: ...
    def deployed(self, sha: str) -> bool: ...


class BotError(RuntimeError):
    pass


class GitHubAPI:
    def __init__(self, repo: str, token: str, *, client: httpx.AsyncClient | None = None) -> None:
        self.repo = repo
        self._client = client or httpx.AsyncClient(base_url="https://api.github.com", timeout=60)
        self._headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                         "X-GitHub-Api-Version": "2022-11-28"}

    async def _req(self, method: str, path: str, **kw: object) -> dict:
        resp = await self._client.request(method, f"/repos/{self.repo}{path}", headers=self._headers, **kw)
        if resp.status_code >= 400:
            raise BotError(f"GitHub {method} {path}: {resp.status_code} {resp.text[:300]}")
        return resp.json() if resp.content else {}

    async def create_pr(self, head: str, base: str, title: str, body: str) -> dict:
        return await self._req("POST", "/pulls", json={"head": head, "base": base, "title": title, "body": body})

    async def get_pr(self, number: int) -> dict:
        return await self._req("GET", f"/pulls/{number}")

    async def diff(self, number: int) -> str:
        resp = await self._client.get(f"/repos/{self.repo}/pulls/{number}",
                                      headers={**self._headers, "Accept": "application/vnd.github.diff"})
        if resp.status_code >= 400:
            raise BotError(f"GitHub diff for #{number}: {resp.status_code}")
        return resp.text

    async def check_runs(self, sha: str) -> list[dict]:
        return (await self._req("GET", f"/commits/{sha}/check-runs", params={"per_page": 100}))["check_runs"]

    async def merge(self, number: int, sha: str, title: str) -> dict:
        return await self._req("PUT", f"/pulls/{number}/merge",
                               json={"sha": sha, "merge_method": "squash", "commit_title": title})

    async def comment(self, number: int, body: str) -> None:
        await self._req("POST", f"/issues/{number}/comments", json={"body": body})

    async def close(self, number: int) -> None:
        await self._req("PATCH", f"/pulls/{number}", json={"state": "closed"})

    async def add_label(self, number: int, label: str) -> None:
        await self._req("POST", f"/issues/{number}/labels", json={"labels": [label]})


def checks_state(runs: list[dict], required: tuple[str, ...]) -> tuple[PRState, str, bool]:
    """The latest non-skipped run of each check decides. Every required check must be present and
    green and nothing may have failed. Only ``evals`` missing (it waits for the run-evals label) is
    ``needs_evals``; a skipped run is never a pass and never hides an earlier result."""
    latest: dict[str, dict] = {}
    for r in sorted(runs, key=lambda r: r.get("id", 0)):
        if r.get("status") == "completed" and r.get("conclusion") in ("skipped", "neutral"):
            continue
        latest[r["name"]] = r
    failed = sorted(n for n, r in latest.items() if r.get("status") == "completed" and r.get("conclusion") in FAILED)
    if failed:
        return "failed", "failed checks: " + ", ".join(failed), "guard" in failed
    running = sorted(n for n, r in latest.items() if r.get("status") != "completed")
    missing = [n for n in required if n not in latest]
    if not running and missing == ["evals"]:
        return "needs_evals", "test and guard are green; evals have not run", False
    if missing or running:
        return "pending", "waiting for: " + ", ".join(sorted(set(missing + running))), False
    not_success = sorted(n for n in required if latest[n].get("conclusion") != "success")
    if not_success:
        return "failed", "required checks did not succeed: " + ", ".join(not_success), False
    return "green", "all checks passed", False


class GitBot:
    def __init__(self, repo_dir: Path, worktrees: Path, github_repo: str, token: str | None, *,
                 api: GitHubAPI | None = None, base: str = "main") -> None:
        self.repo_dir = repo_dir
        self.worktrees = worktrees
        self.base = base
        self._token = token
        self.api = api or (GitHubAPI(github_repo, token) if token else None)

    @property
    def can_push(self) -> bool:
        return self.api is not None

    def _env(self) -> dict[str, str]:
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"),  # noqa: S108
               "GIT_TERMINAL_PROMPT": "0"}
        if self._token:
            basic = base64.b64encode(f"x-access-token:{self._token}".encode()).decode()
            env |= {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
                    "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {basic}"}
        return env

    def git(self, *args: str, cwd: Path | None = None) -> str:
        proc = subprocess.run(  # noqa: S603
            ["git", "-c", f"user.name={BOT_NAME}", "-c", f"user.email={BOT_EMAIL}", *args],  # noqa: S607
            cwd=cwd or self.repo_dir, env=self._env(), capture_output=True, text=True, timeout=300,
        )
        if proc.returncode != 0:
            raise BotError(f"git {args[0]} failed: {proc.stderr.strip()[:500]}")
        return proc.stdout.strip()

    def _worktree(self, name: str, start: str) -> Path:
        path = self.worktrees / name
        if path.exists():
            self.git("worktree", "remove", "--force", str(path))
        self.worktrees.mkdir(parents=True, exist_ok=True)
        self.git("worktree", "add", "--detach", str(path), start)
        return path

    def _drop(self, path: Path) -> None:
        try:
            self.git("worktree", "remove", "--force", str(path))
        except BotError:
            shutil.rmtree(path, ignore_errors=True)
            self.git("worktree", "prune")

    def _start_point(self, rev: str) -> str:
        self.git("fetch", "--quiet", "origin", self.base)
        if _SHA.match(rev):
            try:
                self.git("merge-base", "--is-ancestor", rev, f"origin/{self.base}")
                return rev
            except BotError:
                pass
        return f"origin/{self.base}"

    async def open_pr(self, proposal: CodeProposal) -> TrackedPR:
        if self.api is None:
            raise BotError("no GitHub token (RESEARCH_BOT_GITHUB_TOKEN)")
        wt = self._worktree(proposal.epoch_id, self._start_point(proposal.base_rev))
        try:
            root = wt.resolve()
            for change in proposal.changes:
                target = (wt / change.path).resolve()
                if not target.is_relative_to(root) or ".git" in target.relative_to(root).parts:
                    raise BotError(f"path escapes the worktree: {change.path}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(change.content)
            self.git("checkout", "--quiet", "-B", proposal.branch, cwd=wt)
            self.git("add", "--", *[c.path for c in proposal.changes], cwd=wt)
            self.git("commit", "--quiet", "-m", f"selfdev: {proposal.summary}", "-m",
                     f"Epoch {proposal.epoch_id}. Proposed by the developer agent.", cwd=wt)
            head = self.git("rev-parse", "HEAD", cwd=wt)
            self.git("push", "--quiet", "--force", "origin", f"HEAD:refs/heads/{proposal.branch}", cwd=wt)
        finally:
            self._drop(wt)
        body = pr_body(proposal)
        pr = await self.api.create_pr(proposal.branch, self.base, f"selfdev: {proposal.summary}"[:250], body)
        return TrackedPR(number=pr["number"], url=pr["html_url"], branch=proposal.branch, epoch_id=proposal.epoch_id,
                         head_sha=head, title=pr["title"], files=[c.path for c in proposal.changes])

    async def status(self, pr: TrackedPR) -> PRStatus:
        assert self.api is not None
        data = await self.api.get_pr(pr.number)
        if data.get("merged"):
            return PRStatus("merged", "merged", merge_sha=data.get("merge_commit_sha"))
        if data.get("state") == "closed":
            return PRStatus("closed", "closed without merging")
        sha = data["head"]["sha"]
        if sha != pr.head_sha:
            return PRStatus("failed", f"head moved to {sha[:12]}; only the bot's own commit may merge")
        if data.get("mergeable") is False:
            return PRStatus("failed", "merge conflicts with main")
        state, detail, guard_failed = checks_state(await self.api.check_runs(sha),
                                                   REQUIRED_REVERT if pr.revert else REQUIRED)
        if state in ("green", "needs_evals"):
            # The CI guard runs from the PR's own workflow file, so check the diff here too.
            verdict = evaluate(parse_unified_diff(await self.api.diff(pr.number)), pr.branch)
            if not verdict.eligible:
                return PRStatus("failed", "host guard: " + "; ".join(verdict.reasons)[:500], guard_failed=True)
        if state == "needs_evals" and pr.evals_requested:
            return PRStatus("pending", "waiting for evals to start")
        return PRStatus(state, detail, guard_failed=guard_failed)

    async def request_evals(self, pr: TrackedPR, baseline: str | None) -> None:
        """Post the baseline report (read by CI only from this token's own comments), then label."""
        assert self.api is not None
        body = f"{BASELINE_MARKER}\nRequesting one full eval run on this PR head."
        if baseline:
            body += f" Baseline (latest weekly eval):\n\n```json\n{baseline}\n```"
        await self.api.comment(pr.number, body)
        await self.api.add_label(pr.number, EVALS_LABEL)

    async def merge(self, pr: TrackedPR) -> str:
        assert self.api is not None
        return (await self.api.merge(pr.number, pr.head_sha, pr.title or pr.branch))["sha"]

    async def close(self, pr: TrackedPR, reason: str) -> None:
        assert self.api is not None
        await self.api.comment(pr.number, f"Closed by the scheduler: {reason}\n\nThe proposal is not adopted.")
        await self.api.close(pr.number)

    async def revert(self, merge_sha: str, epoch_id: str, reason: str) -> TrackedPR:
        if self.api is None:
            raise BotError("no GitHub token (RESEARCH_BOT_GITHUB_TOKEN)")
        branch = f"{REVERT_PREFIX}{merge_sha[:12]}"
        wt = self._worktree(f"revert-{merge_sha[:12]}", self._start_point(""))
        try:
            parents = self.git("rev-list", "--parents", "-n", "1", merge_sha, cwd=wt).split()
            self.git("checkout", "--quiet", "-B", branch, cwd=wt)
            self.git("revert", "--no-edit", *(["-m", "1"] if len(parents) > 2 else []), merge_sha, cwd=wt)
            head = self.git("rev-parse", "HEAD", cwd=wt)
            self.git("push", "--quiet", "--force", "origin", f"HEAD:refs/heads/{branch}", cwd=wt)
        finally:
            self._drop(wt)
        title = f"selfdev: revert {merge_sha[:12]}"
        pr = await self.api.create_pr(branch, self.base, title,
                                      f"Automatic rollback of {merge_sha}.\n\nWhy: {reason}\n")
        return TrackedPR(number=pr["number"], url=pr["html_url"], branch=branch, epoch_id=epoch_id, head_sha=head,
                         title=title, revert=True, reverts_sha=merge_sha)

    def deployed(self, sha: str) -> bool:
        """The updater fast-forwards this checkout only after the offline tests pass."""
        try:
            self.git("cat-file", "-e", f"{sha}^{{commit}}")
            self.git("merge-base", "--is-ancestor", sha, "HEAD")
        except BotError:
            return False
        return True


def pr_body(p: CodeProposal) -> str:
    files = "\n".join(f"- `{c.path}`" for c in p.changes)
    rejected = "\n".join(f"- {r}" for r in p.rejected) or "- none"
    return (
        f"Proposed by the developer agent after epoch `{p.epoch_id}`.\n\n"
        f"## Why\n\n{p.rationale}\n\n## Files\n\n{files}\n\n"
        f"## Dropped by the guard before this PR\n\n{rejected}\n\n"
        "Merges automatically only if CI, the frozen evals with positive controls, and the regression "
        "comparison against the base all pass. The next epoch rolls it back if it regresses.\n"
    )
