"""One-click dashboard sign-in: one-time code in the fragment, exchanged for a short-lived session. No network."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from fakes import FakeTurbopuffer
from research.api import create_app
from research.config import Settings
from research.dashboard_cli import base_url, login_url, read_env_value
from research.login import CODE_TTL_S, SESSION_TTL_S, LoginBroker
from research.store import Store

TOKEN = "long-lived-token-abcdef"
DASHBOARDS = Path(__file__).resolve().parents[1] / "dashboard"


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_codes_are_single_use_and_expire():
    clock = Clock()
    broker = LoginBroker(clock=clock)
    code = broker.issue_code()
    session = broker.exchange(code)
    assert session and broker.valid_session(session)
    assert broker.exchange(code) is None  # single use
    late = broker.issue_code()
    clock.t += CODE_TTL_S + 1
    assert broker.exchange(late) is None
    clock.t += SESSION_TTL_S
    assert not broker.valid_session(session)
    assert broker.exchange("not-a-code-at-all-xxxxxxxx") is None


@pytest.fixture
def client():
    with TestClient(create_app(Settings(api_token=SecretStr(TOKEN)), Store(FakeTurbopuffer()))) as c:
        yield c


def test_cli_login_flow_never_puts_the_token_in_the_url(client):
    url = login_url("http://testserver", "library", TOKEN, client)
    assert url.startswith("http://testserver/library#login=") and TOKEN not in url
    code = url.split("#login=", 1)[1]
    session = client.post("/auth/exchange", json={"code": code}).json()["token"]
    assert session != TOKEN
    assert client.get("/library/documents", headers={"Authorization": f"Bearer {session}"}).status_code == 200
    assert client.get("/ingest/jobs", headers={"Authorization": f"Bearer {session}"}).status_code == 200
    again = client.post("/auth/exchange", json={"code": code})
    assert again.status_code == 401 and "research-dashboard" in again.text
    # A browser session cannot mint new codes; only the long-lived token can.
    assert client.post("/auth/login-code", headers={"Authorization": f"Bearer {session}"}).status_code == 401
    assert client.post("/auth/login-code").status_code == 401
    assert client.get("/library/documents", headers={"Authorization": "Bearer made-up"}).status_code == 401
    assert client.post("/auth/exchange", json={"code": "short"}).status_code == 422


def test_env_file_parsing_and_loopback_url(tmp_path, monkeypatch):
    env = tmp_path / "service.env"
    env.write_text("# comment\nTURBOPUFFER_API_KEY=x\nexport RESEARCH_API_TOKEN='abc123'\n")
    assert read_env_value(env, "RESEARCH_API_TOKEN") == "abc123"
    assert read_env_value(env, "MISSING") is None and read_env_value(tmp_path / "nope", "X") is None
    monkeypatch.setenv("RESEARCH_BIND_HOST", "0.0.0.0")  # noqa: S104
    monkeypatch.setenv("RESEARCH_PORT", "8799")
    assert base_url() == "http://127.0.0.1:8799"
    monkeypatch.setenv("RESEARCH_URL", "https://research-agent.example.ts.net/")
    assert base_url() == "https://research-agent.example.ts.net"


@pytest.mark.parametrize("page", ["index.html", "library.html", "chat.html"])
def test_every_dashboard_redeems_the_fragment_code_and_clears_it(page):
    source = (DASHBOARDS / page).read_text()
    redeem = source[source.index("async function redeemLogin"):source.index("async function boot")]
    assert redeem.index("history.replaceState") < redeem.index('fetch("/auth/exchange"')
    assert "sessionStorage.setItem(TOKEN_KEY" in redeem and "localStorage" not in source
    assert "await redeemLogin();" in source[source.index("async function boot"):]
