import json
import subprocess
from pathlib import Path

import httpx
import pytest

from research.selfdev.bot import BotError, GitBot, GitHubAPI, TrackedPR, checks_state
from research.selfdev.models import CodeChange, CodeProposal


def sh(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repos(tmp_path):
    origin = tmp_path / "origin.git"
    sh(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    app = tmp_path / "app"
    sh(tmp_path, "clone", "-q", str(origin), str(app))
    (app / "src/research/agents").mkdir(parents=True)
    (app / "src/research/agents/solver.py").write_text("X = 0\n")
    sh(app, "add", ".")
    sh(app, "commit", "-qm", "base")
    sh(app, "push", "-q", "origin", "HEAD:main")
    return origin, app


class FakeGitHub:
    def __init__(self):
        self.requests = []
        self.pr = {"number": 7, "html_url": "https://github.com/o/r/pull/7", "title": "selfdev: x", "merged": False,
                   "state": "open", "mergeable": True, "head": {"sha": ""}}
        self.runs = []
        self.diff = ""

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, request.url.path, body))
        assert request.headers["authorization"] == "Bearer tok"
        path = request.url.path.removeprefix("/repos/o/r")
        if request.method == "POST" and path == "/pulls":
            return httpx.Response(201, json={**self.pr, "title": body["title"]})
        if request.method == "GET" and path == "/pulls/7" and "diff" in request.headers["accept"]:
            return httpx.Response(200, text=self.diff)
        if request.method == "GET" and path == "/pulls/7":
            return httpx.Response(200, json=self.pr)
        if path.endswith("/check-runs"):
            return httpx.Response(200, json={"check_runs": self.runs})
        if request.method == "PUT" and path == "/pulls/7/merge":
            return httpx.Response(200, json={"sha": "m" * 40, "merged": True})
        return httpx.Response(200, json={})


def bot(app, tmp_path, fake):
    api = GitHubAPI("o/r", "tok", client=httpx.AsyncClient(base_url="https://api.github.com",
                                                          transport=httpx.MockTransport(fake.handler)))
    return GitBot(app, tmp_path / "wt", "o/r", "tok", api=api)


def proposal(base_rev: str) -> CodeProposal:
    return CodeProposal(epoch_id="e1", branch="selfdev/e1", base_rev=base_rev, summary="tune the solver",
                        rationale="because", diff="",
                        changes=[CodeChange(path="src/research/agents/solver.py", content="X = 1\n")])


async def test_open_pr_pushes_a_branch_and_opens_the_pr(repos, tmp_path):
    origin, app = repos
    fake = FakeGitHub()
    b = bot(app, tmp_path, fake)
    pr = await b.open_pr(proposal(sh(app, "rev-parse", "HEAD")))
    assert pr.number == 7 and pr.branch == "selfdev/e1" and pr.files == ["src/research/agents/solver.py"]
    assert sh(origin, "show", "selfdev/e1:src/research/agents/solver.py") == "X = 1"
    assert sh(origin, "log", "-1", "--format=%an %s", "selfdev/e1") == "research-bot selfdev: tune the solver"
    method, path, body = fake.requests[0]
    assert (method, path) == ("POST", "/repos/o/r/pulls") and body["head"] == "selfdev/e1" and body["base"] == "main"
    assert not (tmp_path / "wt" / "e1").exists()

    fake.pr["head"]["sha"] = pr.head_sha
    fake.runs = [{"name": n, "status": "completed", "conclusion": "success"} for n in ("test", "guard", "evals")]
    fake.diff = sh(origin, "diff", "main", "selfdev/e1")
    assert (await b.status(pr)).state == "green"
    fake.diff += ("diff --git a/.github/workflows/selfdev-gate.yml b/.github/workflows/selfdev-gate.yml\n"
                  "--- a/.github/workflows/selfdev-gate.yml\n+++ b/.github/workflows/selfdev-gate.yml\n-x\n+y\n")
    st = await b.status(pr)
    assert st.state == "failed" and st.guard_failed and "host guard" in st.detail
    fake.diff = sh(origin, "diff", "main", "selfdev/e1")
    assert await b.merge(pr) == "m" * 40
    fake.pr["head"]["sha"] = "f" * 40
    st = await b.status(pr)
    assert st.state == "failed" and "head moved" in st.detail


async def test_request_evals_posts_baseline_then_labels(repos, tmp_path):
    _, app = repos
    fake = FakeGitHub()
    b = bot(app, tmp_path, fake)
    pr = TrackedPR(number=7, url="u", branch="selfdev/e1", epoch_id="e1", head_sha="h")
    await b.request_evals(pr, '{"prompt_version": 1, "results": []}')
    (m1, p1, b1), (m2, p2, b2) = fake.requests
    assert (m1, p1) == ("POST", "/repos/o/r/issues/7/comments") and "selfdev-eval-baseline" in b1["body"]
    assert '```json\n{"prompt_version": 1' in b1["body"]
    assert (m2, p2, b2) == ("POST", "/repos/o/r/issues/7/labels", {"labels": ["run-evals"]})


async def test_path_escape_is_refused(repos, tmp_path):
    _, app = repos
    p = proposal("")
    p.changes = [CodeChange(path="../outside.py", content="x\n")]
    with pytest.raises(BotError):
        await bot(app, tmp_path, FakeGitHub()).open_pr(p)
    assert not (tmp_path / "wt" / "outside.py").exists()


async def test_revert_and_deployed(repos, tmp_path):
    origin, app = repos
    (app / "src/research/agents/solver.py").write_text("X = 2\n")
    sh(app, "commit", "-qam", "selfdev change")
    sh(app, "push", "-q", "origin", "HEAD:main")
    change = sh(app, "rev-parse", "HEAD")
    b = bot(app, tmp_path, FakeGitHub())
    assert b.deployed(change) and not b.deployed("0" * 40)
    pr = await b.revert(change, "e1", "regressed")
    assert pr.revert and pr.reverts_sha == change and pr.branch == f"selfdev/revert-{change[:12]}"
    assert sh(origin, "show", f"{pr.branch}:src/research/agents/solver.py") == "X = 0"


def test_no_token_means_no_pushes(repos, tmp_path):
    _, app = repos
    assert GitBot(app, tmp_path / "wt", "o/r", None).can_push is False


def test_token_reaches_git_by_env_not_argv(repos, tmp_path):
    _, app = repos
    env = GitBot(app, tmp_path / "wt", "o/r", "secret-token")._env()
    assert env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
    assert "secret-token" not in env["GIT_CONFIG_VALUE_0"] and env["GIT_TERMINAL_PROMPT"] == "0"


@pytest.mark.parametrize(("runs", "required", "state"), [
    ([], ("test", "guard"), "pending"),
    ([{"name": "test", "status": "in_progress"}, {"name": "guard", "status": "completed", "conclusion": "success"}],
     ("test", "guard"), "pending"),
    ([{"name": "test", "status": "completed", "conclusion": "success"},
      {"name": "guard", "status": "completed", "conclusion": "success"}], ("test", "guard"), "green"),
    ([{"name": "test", "status": "completed", "conclusion": "success"},
      {"name": "guard", "status": "completed", "conclusion": "success"},
      {"name": "evals", "status": "completed", "conclusion": "skipped"}], ("test", "guard", "evals"), "needs_evals"),
    ([{"id": 1, "name": "evals", "status": "completed", "conclusion": "success"},
      {"id": 2, "name": "evals", "status": "completed", "conclusion": "skipped"},
      {"id": 1, "name": "test", "status": "completed", "conclusion": "success"}], ("test", "evals"), "green"),
    ([{"id": 1, "name": "evals", "status": "completed", "conclusion": "failure"},
      {"id": 2, "name": "evals", "status": "completed", "conclusion": "success"}], ("evals",), "green"),
    ([{"id": 1, "name": "evals", "status": "completed", "conclusion": "success"},
      {"id": 2, "name": "evals", "status": "completed", "conclusion": "failure"}], ("evals",), "failed"),
    ([{"name": "secrets-scan", "status": "completed", "conclusion": "failure"}], ("test",), "failed"),
])
def test_checks_state(runs, required, state):
    assert checks_state(runs, required)[0] == state


def test_guard_failure_is_flagged():
    runs = [{"name": "guard", "status": "completed", "conclusion": "failure"}]
    assert checks_state(runs, ("guard",))[2] is True
    assert TrackedPR(number=1, url="u", branch="b", epoch_id="e", head_sha="h").revert is False
