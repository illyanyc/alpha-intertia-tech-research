"""Execution targets: registry, leases, the worker routes, and a whole epoch run on a worker.

The worker talks to the API app over ``httpx.ASGITransport``, in process: no sockets, no network.
"""

import asyncio
import plistlib
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from agentfakes import ScriptedProvider, caps, prices, routing, seeded_store
from research.api import create_app
from research.config import Settings
from research.epoch import EpochSpec
from research.runtime import build_runtime
from research.workers import cli, system
from research.workers.agent import WorkerAgent, WorkerConfig
from research.workers.client import ControlPlane
from research.workers.models import Heartbeat
from research.workers.registry import RegistrationError, WorkerRegistry
from test_epoch import TRAVEL, refusing

TOKEN = "dash-token-workers-1"
H = {"Authorization": f"Bearer {TOKEN}"}


class Clock:
    def __init__(self) -> None:
        self.t = datetime(2026, 12, 9, 12, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.t

    def advance(self, s: float) -> None:
        self.t += timedelta(seconds=s)


def spec(eid: str = "e1", target: str | None = None) -> EpochSpec:
    return EpochSpec(corpus="quantum", phenomenon=TRAVEL, epoch_id=eid, target=target)


# ---------------------------------------------------------------- registry


def test_codes_are_single_use_expire_and_bind_a_name(tmp_path):
    clock = Clock()
    reg = WorkerRegistry(tmp_path / "w.sqlite", clock=clock)
    code = reg.issue_code()
    wid, token = reg.register(code, "mac-mini")
    assert token.startswith("rw_") and reg.authenticate(token).id == wid
    with pytest.raises(RegistrationError, match="used"):
        reg.register(code, "mac-mini")
    stale = reg.issue_code(ttl_s=10)
    clock.advance(11)
    with pytest.raises(RegistrationError, match="expired"):
        reg.register(stale, "mac-mini")
    with pytest.raises(RegistrationError, match="for worker"):
        reg.register(reg.issue_code("studio"), "mac-mini")
    with pytest.raises(RegistrationError, match="reserved"):
        reg.register(reg.issue_code(), "cloud")
    raw = (tmp_path / "w.sqlite").read_bytes()
    assert token.encode() not in raw and code.encode() not in raw  # only hashes are stored


def test_reregistering_replaces_the_token_and_revoke_requeues(tmp_path):
    reg = WorkerRegistry(tmp_path / "w.sqlite")
    wid, old = reg.register(reg.issue_code(), "mac-mini")
    wid2, new = reg.register(reg.issue_code(), "mac-mini")
    assert wid == wid2 and reg.authenticate(old) is None and reg.authenticate(new) is not None
    reg.enqueue(spec(target="mac-mini"), "mac-mini")
    job, lease = reg.claim(reg.authenticate(new))
    assert job.status == "leased" and reg.leased(lease, wid) is not None
    assert reg.revoke(wid).revoked
    assert reg.authenticate(new) is None and reg.job("e1").status == "queued"
    assert "revoked" in reg.fallback_reason(reg.job("e1"), 0, 120)


def test_online_status_default_target_and_claim_only_own_jobs(tmp_path):
    clock = Clock()
    reg = WorkerRegistry(tmp_path / "w.sqlite", clock=clock, offline_after_s=60)
    wid, token = reg.register(reg.issue_code(), "mac-mini")
    worker = reg.authenticate(token)
    assert not worker.online
    reg.heartbeat(wid, Heartbeat(git_rev="abc", sandbox="sandbox-exec"))
    assert reg.worker(wid).online and reg.worker(wid).heartbeat.sandbox == "sandbox-exec"
    clock.advance(61)
    assert not reg.worker(wid).online
    assert reg.default_target() == "cloud"
    reg.set_default_target("mac-mini")
    assert reg.default_target() == "mac-mini"
    with pytest.raises(RegistrationError):
        reg.set_default_target("nope")
    reg.revoke(wid)
    assert reg.default_target() == "cloud"  # a revoked default reads as cloud

    _, t2 = reg.register(reg.issue_code(), "studio")
    reg.enqueue(spec("e2", "other"), "other")
    assert reg.claim(reg.authenticate(t2)) is None


def test_lease_expiry_requeues_then_falls_back_after_max_attempts(tmp_path):
    clock = Clock()
    reg = WorkerRegistry(tmp_path / "w.sqlite", clock=clock, lease_s=30, max_attempts=2)
    wid, token = reg.register(reg.issue_code(), "mac-mini")
    w = reg.authenticate(token)
    reg.enqueue(spec(target="mac-mini"), "mac-mini")
    _, lease = reg.claim(w)
    clock.advance(20)
    assert reg.renew(lease, wid) is not None
    clock.advance(31)
    assert reg.renew(lease, wid) is None  # expired: 409 for the worker
    assert reg.expire_leases() == 1 and reg.job("e1").status == "queued"
    _, lease2 = reg.claim(w)
    assert lease2 != lease and reg.job("e1").attempts == 2
    clock.advance(31)
    reg.expire_leases()
    assert reg.claim(w) is None  # out of attempts
    assert "lost the lease" in reg.fallback_reason(reg.job("e1"), 0, 120)
    assert reg.take_back("e1", "gone") and not reg.take_back("e1", "again")
    assert reg.job("e1").status == "fallback"


def test_cancel_reaches_the_worker_and_queued_jobs_cancel_at_once(tmp_path):
    reg = WorkerRegistry(tmp_path / "w.sqlite")
    wid, token = reg.register(reg.issue_code(), "mac-mini")
    reg.enqueue(spec(target="mac-mini"), "mac-mini")
    _, lease = reg.claim(reg.authenticate(token))
    reg.request_cancel("e1")
    assert reg.renew(lease, wid).cancel_requested
    assert reg.finish(lease, wid, ok=False, error="cancelled").status == "cancelled"
    reg.enqueue(spec("e2", "mac-mini"), "mac-mini")
    reg.request_cancel("e2")
    assert reg.job("e2").status == "cancelled" and reg.claim(reg.authenticate(token)) is None


# ---------------------------------------------------------------- keychain and stats


def test_token_goes_to_the_keychain_on_stdin_never_argv(monkeypatch):
    calls = []
    store: dict[str, str] = {}

    def fake_run(args, stdin=None):
        calls.append((args, stdin))
        if args[:2] == ["security", "-i"]:
            store["t"] = stdin.split(" -w ")[1].strip()
            return type("R", (), {"returncode": 0, "stdout": ""})()
        return type("R", (), {"returncode": 0 if store else 44, "stdout": store.get("t", "") + "\n"})()

    monkeypatch.setattr(system, "_run", fake_run)
    system.store_token("mac-mini", "rw_SECRETtoken-1")
    assert system.read_token("mac-mini") == "rw_SECRETtoken-1"
    assert all("rw_SECRETtoken-1" not in " ".join(args) for args, _ in calls)
    with pytest.raises(ValueError):
        system.store_token("mac-mini", "rw_bad; rm -rf ~")


def test_vm_stat_parse():
    text = ('Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:  1000.\n'
            'Pages active:  65536.\nPages wired down:  32768.\n"Pages occupied by compressor":  32768.\n')
    assert system.parse_vm_stat(text) == 2048
    assert system.stats().cpu_count


# ---------------------------------------------------------------- API and a worker epoch


async def make_app(tmp_path, **cap_kw):
    store, _ = await seeded_store()
    settings = Settings(api_token=SecretStr(TOKEN), state_dir=tmp_path / "api", repo_dir=tmp_path)
    provider = ScriptedProvider("fake", refusing)
    rt = await build_runtime(settings, store=store, providers={"fake": provider}, prices=prices(),
                             caps=caps(**cap_kw), routing=routing())
    return create_app(settings, runtime=rt), rt, provider


def http(app, token=None) -> httpx.AsyncClient:
    headers = {"Authorization": f"Bearer {token}"} if token else H
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://cp", headers=headers)


async def registered(app, name="mac-mini") -> tuple[ControlPlane, str]:
    async with http(app) as dash:
        code = (await dash.post("/workers/registration-code", json={"name": name})).json()["code"]
    cp = ControlPlane("http://cp", transport=httpx.ASGITransport(app=app))
    reply = await cp.register(code, name, "test")
    await cp.close()
    return ControlPlane("http://cp", reply.token, transport=httpx.ASGITransport(app=app)), reply.token


def agent(tmp_path, cp) -> WorkerAgent:
    cfg = WorkerConfig(control_url="http://cp", name="mac-mini", app_dir=tmp_path, state_dir=tmp_path / "worker",
                       poll_s=0.05, heartbeat_s=0.05)
    return WorkerAgent(cfg, cp)


async def until(pred, limit_s=10.0):
    deadline = asyncio.get_running_loop().time() + limit_s
    while asyncio.get_running_loop().time() < deadline:
        if value := await pred():
            return value
        await asyncio.sleep(0.02)
    raise AssertionError("condition not met in time")


async def test_dashboard_routes_and_auth(tmp_path):
    app, rt, _ = await make_app(tmp_path)
    async with app.router.lifespan_context(app), http(app) as dash:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://cp") as anon:
            assert (await anon.get("/execution")).status_code == 401
        cp, token = await registered(app)
        view = (await dash.get("/execution")).json()
        assert view["default_target"] == "cloud" and view["targets"] == ["cloud", "mac-mini"]
        assert (await dash.post("/execution/target", json={"target": "nope"})).status_code == 422
        set_target = await dash.post("/execution/target", json={"target": "mac-mini"})
        assert set_target.json()["default_target"] == "mac-mini"
        bad = await dash.post("/epochs", json={"corpus": "quantum", "phenomenon": TRAVEL, "target": "ghost"})
        assert bad.status_code == 422
        await cp.heartbeat(Heartbeat(sandbox="sandbox-exec"))
        w = (await dash.get("/execution")).json()["workers"][0]
        assert w["online"] and w["heartbeat"]["stats"]["cpu_count"] is None
        async with http(app, token) as wk:
            assert (await wk.post("/worker/leases/not-a-lease/renew")).status_code == 409
            assert (await wk.post("/execution/target", json={"target": "cloud"})).status_code == 401
        assert (await dash.post(f"/workers/{w['id']}/revoke")).json()["revoked"]
        assert (await dash.get("/execution")).json()["default_target"] == "cloud"
        with pytest.raises(Exception, match="401"):
            await cp.heartbeat(Heartbeat())
        await cp.close()


async def test_epoch_runs_on_the_worker_with_the_central_ledger(tmp_path):
    app, rt, provider = await make_app(tmp_path)
    async with app.router.lifespan_context(app), http(app) as dash:
        app.state.manager.dispatcher.poll_s = 0.02
        cp, _ = await registered(app)
        worker = agent(tmp_path, cp)
        await cp.heartbeat(worker.heartbeat())
        await dash.post("/execution/target", json={"target": "mac-mini"})
        eid = (await dash.post("/epochs", json={"corpus": "quantum", "phenomenon": TRAVEL})).json()["epoch_id"]
        await until(worker.run_once)
        record = await until(lambda: rt.sink.load(eid))
        assert record.outcome == "refused" and record.spec.target == "mac-mini"
        assert [c.name for c in record.checks][-1] == "Citations" and all(c.passed for c in record.checks)
        assert {c["role"] for c in provider.calls} == {"research", "solver"}  # the API made the provider calls
        budget = await rt.ledger.budget(eid)
        assert budget.epoch_usd_spent > 0 and budget.epoch_usd_reserved == 0
        assert await rt.ledger.epochs_today() == 1
        assert (rt.sink.traces / f"{eid}.json").exists()
        assert app.state.workers.job(eid).status == "done"
        live = (await dash.get("/live?events=500")).json()
        kinds = {e["kind"] for e in live["events"] if e["epoch_id"] == eid}
        assert {"dispatched", "started", "completion", "finished"} <= kinds
        worker_events = [e for e in live["events"] if e["payload"].get("worker") == "mac-mini"]
        assert any(e["kind"] == "completion" and e["payload"]["reasoning"] for e in worker_events)  # thinking steps
        convs = await rt.conversations.summaries(kind="handoff", epoch_id=eid, limit=10)
        assert convs  # handoffs recorded centrally
        await cp.close()


async def test_caps_hold_on_the_worker(tmp_path):
    app, rt, _ = await make_app(tmp_path, epoch_usd=0.000001)
    async with app.router.lifespan_context(app), http(app) as dash:
        app.state.manager.dispatcher.poll_s = 0.02
        cp, _ = await registered(app)
        worker = agent(tmp_path, cp)
        await cp.heartbeat(worker.heartbeat())
        body = {"corpus": "quantum", "phenomenon": TRAVEL, "target": "mac-mini"}
        eid = (await dash.post("/epochs", json=body)).json()["epoch_id"]
        await until(worker.run_once)
        record = await until(lambda: rt.sink.load(eid))
        assert record.outcome == "budget" and "BudgetExceeded" in record.error
        assert (await rt.ledger.budget(eid)).epoch_usd_spent == 0
        await cp.close()


async def test_offline_worker_falls_back_to_cloud(tmp_path):
    app, rt, _ = await make_app(tmp_path)
    async with app.router.lifespan_context(app), http(app) as dash:
        app.state.manager.dispatcher.poll_s = 0.02
        app.state.manager.dispatcher.fallback_after_s = 0.0
        cp, _ = await registered(app)  # registered, never heartbeats: offline
        body = {"corpus": "quantum", "phenomenon": TRAVEL, "target": "mac-mini"}
        eid = (await dash.post("/epochs", json=body)).json()["epoch_id"]
        record = await until(lambda: rt.sink.load(eid))
        assert record.outcome == "refused"
        assert app.state.workers.job(eid).status == "fallback"
        events = (await dash.get("/live?events=500")).json()["events"]
        assert any(e["kind"] == "fallback" and e["epoch_id"] == eid for e in events)
        await cp.close()


async def test_dashboard_cancel_reaches_the_worker(tmp_path):
    app, rt, _ = await make_app(tmp_path)
    async with app.router.lifespan_context(app), http(app) as dash:
        app.state.manager.dispatcher.poll_s = 0.02
        app.state.workers.lease_s = 3.0
        cp, _ = await registered(app)
        worker = agent(tmp_path, cp)
        await cp.heartbeat(worker.heartbeat())
        gate = asyncio.Event()
        real_search = rt.store.search

        async def slow_search(req, **kw):
            await gate.wait()
            return await real_search(req, **kw)

        rt.store.search = slow_search
        body = {"corpus": "quantum", "phenomenon": TRAVEL, "target": "mac-mini"}
        eid = (await dash.post("/epochs", json=body)).json()["epoch_id"]
        run = asyncio.create_task(until(worker.run_once))
        await until(lambda: asyncio.sleep(0, result=getattr(app.state.workers.job(eid), "status", "") == "leased"))
        assert (await dash.post("/queue/cancel")).json()["cancelled"]
        record = await until(lambda: rt.sink.load(eid))
        gate.set()
        await run
        assert record.outcome == "error" and "cancelled" in record.error
        assert app.state.workers.job(eid).cancel_requested
        await cp.close()


async def test_cli_register_keeps_the_token_out_of_the_config(tmp_path, monkeypatch):
    app, rt, _ = await make_app(tmp_path)
    async with app.router.lifespan_context(app), http(app) as dash:
        code = (await dash.post("/workers/registration-code", json={"name": "mac-mini"})).json()["code"]
        stored: dict[str, str] = {}
        monkeypatch.setattr(cli, "read_code", lambda: code)
        monkeypatch.setattr(system, "store_token", lambda name, token: stored.update({name: token}))
        monkeypatch.setattr(system, "read_token", lambda name: stored.get(name))
        monkeypatch.setattr(system, "delete_token", lambda name: stored.pop(name, None) is not None)
        monkeypatch.setattr(cli, "ControlPlane",
                            lambda url, token=None: ControlPlane(url, token, transport=httpx.ASGITransport(app=app)))
        cfg = WorkerConfig(control_url="http://cp", name="mac-mini", app_dir=tmp_path, state_dir=tmp_path / "w")
        path = tmp_path / "worker.json"
        assert await cli.register(cfg, path, force=False) == 0
        assert stored["mac-mini"].startswith("rw_") and stored["mac-mini"] not in path.read_text()
        monkeypatch.setattr(cli, "read_code", lambda: pytest.fail("a valid registration is kept"))
        assert await cli.register(cfg, path, force=False) == 0  # idempotent
        assert await cli.status(cfg) == 3  # registered, no heartbeat yet
        assert await cli.deregister(cfg) == 0
        assert app.state.workers.by_name("mac-mini").revoked


# ---------------------------------------------------------------- setup script and launchd


ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "scripts" / "setup-mac-worker.sh"


def test_setup_script_parses_and_documents_its_flags():
    subprocess.run(["bash", "-n", str(SETUP)], check=True)
    out = subprocess.run(["bash", str(SETUP), "--help"], capture_output=True, text=True, check=True).stdout
    for flag in ("--uninstall", "--with-lean", "--name", "--url", "--reregister", "--code-stdin"):
        assert flag in out
    bad = subprocess.run(["bash", str(SETUP), "--bogus"], capture_output=True, text=True)
    assert bad.returncode == 2
    text = SETUP.read_text()
    assert 'DEFAULT_URL="https://research-agent.tail726efa.ts.net"' in text
    assert "TOKEN" not in text.replace("research-worker", "")  # the script never handles the token itself
    if shutil.which("shellcheck"):
        subprocess.run(["shellcheck", str(SETUP)], check=True)


@pytest.mark.skipif(sys.platform == "darwin", reason="checks the refusal on other systems")
def test_setup_script_refuses_off_macos():
    r = subprocess.run(["bash", str(SETUP)], capture_output=True, text=True)
    assert r.returncode == 1 and "macOS" in r.stderr


def test_worker_plist_renders_and_drains_on_restart():
    template = (ROOT / "deploy" / "home" / "launchd" / "com.alphainertia.research.worker.plist").read_text()
    data = plistlib.loads(template.replace("@APP_DIR@", "/Users/x/app").replace("@HOME@", "/Users/x").encode())
    assert data["ProgramArguments"] == ["/Users/x/app/.venv/bin/research-worker", "run"]
    assert data["KeepAlive"] is True and data["ExitTimeOut"] >= 3600
    assert "worker" in (ROOT / "deploy" / "update.sh").read_text().split("for svc in api")[1].split(";")[0]


def test_dashboard_has_the_execution_controls():
    page = (ROOT / "dashboard" / "index.html").read_text()
    for needle in ("Run next epoch on", 'id="epoch-target"', "Revoke", "/workers/registration-code", "last heartbeat"):
        assert needle in page
