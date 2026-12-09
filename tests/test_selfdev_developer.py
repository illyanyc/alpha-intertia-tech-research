import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from agentfakes import ScriptedProvider, caps, prices, routing, seeded_store
from research.api import create_app
from research.config import Settings
from research.epoch import EpochRecord, EpochSpec
from research.models import ReviewProposal
from research.prompting import PromptLibrary
from research.runtime import build_runtime
from research.selfdev.control import AutonomyStore
from research.selfdev.developer import (
    DeveloperEnvironmentError,
    assert_clean_environment,
    developer_messages,
    run_developer,
)
from research.selfdev.models import DeveloperReply

ROOT = Path(__file__).resolve().parents[1]
TOKEN, DEV = "dash-token-123456", "dev-token-123456"


def record(epoch_id: str = "20261209T000000Z-abc123") -> EpochRecord:
    return EpochRecord(epoch_id=epoch_id, spec=EpochSpec(corpus="quantum", phenomenon="logical qubit error rates"),
                       prompt_version=1, git_rev="abc", started_at=datetime(2026, 12, 9, tzinfo=UTC), outcome="blocked")


@pytest.fixture
def repo(tmp_path):
    for rel in ("prompts", "src/research/agents", "dashboard"):
        shutil.copytree(ROOT / rel, tmp_path / rel)
    return tmp_path


class FakeDev:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def complete(self, epoch_id, system, user):
        self.calls.append((epoch_id, system, user))
        out = self.replies.pop(0)
        return out if isinstance(out, str) else json.dumps(out)


def test_messages_carry_header_rules_review_notes_and_files(repo):
    review = ReviewProposal(epoch_id="e", passed=[], failed=["Pack: FAIL"], prompt_edits={"solver.md": "x"},
                            tool_notes=[], code_notes=["research.py should retry empty queries"], adopt=False)
    system, user = developer_messages(record(), review, repo, PromptLibrary(repo / "prompts"))
    assert system.startswith((repo / "prompts" / "HEADER.md").read_text().strip()[:40])
    assert "You are the developer agent" in system
    assert "research.py should retry empty queries" in user and '"prompt_edits"' not in user
    assert "src/research/agents/research.py" in user and "src/research/agents/review.py" not in user
    assert "prompts/HEADER.md" not in user.split("Editable files:")[1]


async def test_finalize_keeps_allowlisted_drops_the_rest_and_bumps_version(repo):
    solver = (repo / "src/research/agents/solver.py").read_text()
    reply = DeveloperReply(summary="retry empty searches", rationale="the pack had no support", changes=[
        {"path": "src/research/agents/solver.py", "content": solver + "\nRETRIES = 2\n"},
        {"path": "prompts/solver.md", "content": "You are the solver. Be careful.\n"},
        {"path": "src/research/spend.py", "content": "raise SystemExit\n"},
        {"path": "src/research/agents/research.py", "content": "import os\nKEY = os.environ['X']\n"},
    ], protected_requests=[{"path": "config/caps.toml", "why": "the epoch cap is too low"}])
    proposal = await run_developer(FakeDev("not json", reply.model_dump()), record(), None, repo)
    paths = [c.path for c in proposal.changes]
    assert paths == ["src/research/agents/solver.py", "prompts/solver.md", "prompts/VERSION"]
    version = int((repo / "prompts/VERSION").read_text())
    assert proposal.changes[-1].content == f"{version + 1}\n"
    assert proposal.actionable and proposal.verdict.eligible and proposal.branch == "selfdev/" + record().epoch_id
    assert any("spend.py: not allowlisted" in r for r in proposal.rejected)
    assert any("research.py" in r and "environment" in r for r in proposal.rejected)
    kinds = sorted(c.kind for c in proposal.checkpoints)
    assert kinds == ["cap_increase", "protected_core"]
    assert "diff --git a/src/research/agents/solver.py" in proposal.diff


async def test_empty_or_invalid_replies_produce_no_change(repo):
    proposal = await run_developer(FakeDev("x", "y"), record(), None, repo)
    assert not proposal.actionable and proposal.changes == [] and "invalid" in proposal.rationale
    nothing = await run_developer(FakeDev({"summary": "nothing", "rationale": "fine", "changes": []}), record(), None,
                                  repo)
    assert not nothing.actionable


def test_developer_refuses_credentials():
    with pytest.raises(DeveloperEnvironmentError):
        assert_clean_environment({"ANTHROPIC_API_KEY": "x"})
    with pytest.raises(DeveloperEnvironmentError):
        assert_clean_environment({"RESEARCH_BOT_GITHUB_TOKEN": "x"})
    assert_clean_environment({"RESEARCH_SERVICE_URL": "http://127.0.0.1:8710"})


async def make_app(tmp_path, respond):
    store, _ = await seeded_store()
    settings = Settings(api_token=SecretStr(TOKEN), developer_token=SecretStr(DEV), state_dir=tmp_path,
                        repo_dir=tmp_path)
    provider = ScriptedProvider("fake", respond)
    rt = await build_runtime(settings, store=store, providers={"fake": provider}, prices=prices(), caps=caps(),
                             routing=routing())
    return create_app(settings, runtime=rt), provider, rt


async def test_dev_proxy_is_fixed_to_the_developer_role_and_reserved(tmp_path):
    app, provider, rt = await make_app(tmp_path, lambda role, s, u: {"role": role})
    body = {"epoch_id": "e1", "system": "You are the developer agent.", "user": "hi"}
    with TestClient(app) as c:
        assert c.post("/internal/dev/complete", json=body).status_code == 401
        assert c.post("/internal/dev/complete", json=body,
                      headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 401
        r = c.post("/internal/dev/complete", json=body, headers={"Authorization": f"Bearer {DEV}"})
        assert r.status_code == 200 and json.loads(r.json()["text"]) == {"role": "developer"}
    assert provider.calls[0]["role"] == "developer"
    assert (await rt.ledger.budget("dev:e1")).epoch_usd_spent > 0


async def test_autonomy_controls(tmp_path):
    app, _, _ = await make_app(tmp_path, lambda role, s, u: {})
    h = {"Authorization": f"Bearer {TOKEN}"}
    with TestClient(app) as c:
        assert c.get("/autonomy").status_code == 401
        view = c.get("/autonomy", headers=h).json()
        assert view["control"]["paused"] is False and view["checkpoints"] == []
        assert c.post("/autonomy/pause", json={}, headers=h).json()["paused"] is True
        killed = c.post("/autonomy/kill", json={"reason": "test"}, headers=h).json()
        assert killed["killed"] is True
        assert c.get("/status", headers=h).json()["queue"]["paused"] is True
        resumed = c.post("/autonomy/resume", headers=h).json()
        assert resumed["killed"] is False and resumed["paused"] is False
        assert c.get("/status", headers=h).json()["queue"]["paused"] is False

        cp = AutonomyStore(tmp_path).add_checkpoint("rollbacks", "three in a row", ref="consecutive")
        assert [x["id"] for x in c.get("/autonomy", headers=h).json()["checkpoints"]] == [cp.id]
        assert c.post("/autonomy/checkpoints/nope/resolve", json={}, headers=h).status_code == 404
        assert c.post(f"/autonomy/checkpoints/{cp.id}/resolve", json={"note": "ok"}, headers=h).status_code == 200
        assert c.get("/autonomy", headers=h).json()["checkpoints"] == []
        day = c.get("/autonomy", headers=h).json()["digest_days"][0]
        text = c.get(f"/autonomy/digest/{day}", headers=h).text
        assert "kill switch: test" in text and "resolved checkpoint" in text
        assert c.get("/autonomy/digest/..%2Fetc", headers=h).status_code == 404
