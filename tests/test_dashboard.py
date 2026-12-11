import asyncio
import re
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from agentfakes import ScriptedProvider, caps, prices, routing, seeded_store
from research.api import create_app
from research.config import Settings
from research.runtime import build_runtime
from test_epoch import TRAVEL, refusing

TOKEN = "dash-token-123456"
H = {"Authorization": f"Bearer {TOKEN}"}
DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard" / "index.html"


async def make_runtime(tmp_path, confirmed=True):
    store, _ = await seeded_store()
    settings = Settings(api_token=SecretStr(TOKEN), state_dir=tmp_path, repo_dir=tmp_path)
    rt = await build_runtime(settings, store=store, providers={"fake": ScriptedProvider("fake", refusing)},
                             prices=prices(confirmed), caps=caps(), routing=routing())
    return settings, rt


def wait_for(client, predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate(client)
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("condition not met in time")


async def test_dashboard_is_served_with_strict_headers_and_no_innerhtml(tmp_path):
    settings, rt = await make_runtime(tmp_path)
    with TestClient(create_app(settings, runtime=rt)) as c:
        r = c.get("/")
        assert r.status_code == 200 and "Research epochs" in r.text
        assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
        assert r.headers["cache-control"] == "no-store"
    source = DASHBOARD.read_text()
    assert "innerHTML" not in source and "insertAdjacentHTML" not in source and "eval(" not in source
    assert "localStorage" not in source  # the token lives in session storage only


async def test_status_and_auth(tmp_path):
    settings, rt = await make_runtime(tmp_path)
    with TestClient(create_app(settings, runtime=rt)) as c:
        assert c.get("/status").status_code == 401
        s = c.get("/status", headers=H).json()
        assert s["prompt_version"] >= 1 and s["sandbox"] == "unconfigured"
        assert s["providers"] == ["fake"] and s["queue"]["paused"] is False
        assert s["corpora"]["quantum"] == "quantum-compute"
        assert s["github"]["pulls"].endswith("/pulls")
        pace = s["pace"]  # continuous research: the pace is the brake, shown on Overview
        assert pace["can_start"] and pace["allowance_today_usd"] > 0 and pace["epochs_per_day"] > 0
        assert isinstance(s["packs"], dict)


async def test_queue_runs_epoch_and_detail_and_trace_are_readable(tmp_path):
    settings, rt = await make_runtime(tmp_path)
    with TestClient(create_app(settings, runtime=rt)) as c:
        spec = c.post("/epochs", json={"corpus": "quantum", "phenomenon": TRAVEL}, headers=H).json()
        eid = spec["epoch_id"]
        listed = wait_for(c, lambda cl: [e for e in cl.get("/epochs", headers=H).json() if e["epoch_id"] == eid])
        assert listed[0]["outcome"] == "refused" and listed[0]["failed_checks"] == 0
        record = c.get(f"/epochs/{eid}", headers=H).json()
        assert record["card"]["refused"] is True and len(record["checks"]) == 8
        assert record["checks"][-1]["name"] == "Citations" and record["checks"][-1]["passed"] is True
        cit = c.get(f"/epochs/{eid}/citations", headers=H).json()
        assert cit["passed"] is True and cit["artifact_kind"] == "epoch" and cit["sources"][0]["in_manifest"]
        bib = c.get(f"/epochs/{eid}/bibliography", headers=H)
        assert bib.status_code == 200 and "@misc{qc1," in bib.text
        assert c.get(f"/epochs/{eid}/bibliography?format=csl", headers=H).json()[0]["id"] == "qc1"
        assert c.get("/citations/flagged", headers=H).json() == []
        trace = c.get(f"/epochs/{eid}/trace", headers=H).json()
        assert {t["role"] for t in trace} == {"research", "solver"}
        assert all(t["reasoning_kind"] == "summarized" for t in trace)
        live = c.get("/live", headers=H).json()
        kinds = [e["kind"] for e in live["events"]]
        assert "started" in kinds and "completion" in kinds and "stage" in kinds and kinds[-1] == "finished"
        assert c.get("/epochs/../../etc/passwd", headers=H).status_code == 404
        assert c.get("/epochs/nope-123/trace", headers=H).status_code == 404


async def test_pause_holds_the_queue(tmp_path):
    settings, rt = await make_runtime(tmp_path)
    with TestClient(create_app(settings, runtime=rt)) as c:
        assert c.post("/queue/pause", headers=H).json() == {"paused": True}
        c.post("/epochs", json={"corpus": "quantum", "phenomenon": TRAVEL}, headers=H)
        await asyncio.sleep(0.3)
        assert c.get("/epochs", headers=H).json() == []
        assert c.get("/status", headers=H).json()["queue"]["queued"] == 1
        c.post("/queue/resume", headers=H)
        wait_for(c, lambda cl: cl.get("/epochs", headers=H).json())


async def test_unconfirmed_caps_refuse_new_epochs(tmp_path):
    settings, rt = await make_runtime(tmp_path, confirmed=False)
    with TestClient(create_app(settings, runtime=rt)) as c:
        r = c.post("/epochs", json={"corpus": "quantum", "phenomenon": TRAVEL}, headers=H)
        assert r.status_code == 409 and "confirmed" in r.text


@pytest.mark.parametrize(("body", "code"), [({"epoch_usd": 1.0}, 200), ({"epoch_usd": 50.0}, 403),
                                            ({"epochs_per_day": 2}, 200), ({"day_usd": -1}, 422)])
async def test_caps_can_only_go_down(tmp_path, body, code):
    settings, rt = await make_runtime(tmp_path)
    with TestClient(create_app(settings, runtime=rt)) as c:
        assert c.post("/caps", json=body, headers=H).status_code == code


PAGES = {"/": "index.html", "/library": "library.html", "/chat": "chat.html", "/graph": "graph.html"}
SHELL = DASHBOARD.with_name("shell.js")


async def test_shell_assets_are_served_strictly_and_nothing_else_is(tmp_path):
    settings, rt = await make_runtime(tmp_path)
    with TestClient(create_app(settings, runtime=rt)) as c:
        css, js = c.get("/ui/ui.css"), c.get("/ui/shell.js")
        assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
        assert js.status_code == 200 and js.headers["content-type"].startswith("text/javascript")
        assert js.headers["x-content-type-options"] == "nosniff" and js.headers["cache-control"] == "no-store"
        for bad in ("index.html", "..%2Fpyproject.toml", "nope.js"):
            assert c.get(f"/ui/{bad}").status_code == 404
        for path in PAGES:
            page = c.get(path).text
            assert '<link rel="stylesheet" href="/ui/ui.css">' in page
            assert '<script src="/ui/shell.js"></script>' in page and 'id="sidebar"' in page


def test_every_sidebar_entry_has_a_section_on_its_page():
    nav = re.findall(r'\["(\w+)", "([^"]+)", "(/\w*)", "(\w+)"\]', SHELL.read_text())
    assert {label for _, label, _, _ in nav} >= {
        "Overview", "Epochs", "Lab", "Conversations", "Library", "Wanted", "Graph", "Citations", "Ingest jobs",
        "Execution and workers", "Autonomy", "Spend and caps", "Settings"}
    for _, label, path, section in nav:
        assert f'data-section="{section}"' in DASHBOARD.with_name(PAGES[path]).read_text(), label
    source = SHELL.read_text()
    assert "innerHTML" not in source and "insertAdjacentHTML" not in source and "eval(" not in source
    # Local storage holds the topic preference only (never the token): one reference, bound to a prefs handle
    # that is used with TOPIC_KEY alone.
    assert source.count("localStorage") == 1 and "const prefs = window.localStorage;" in source
    assert set(re.findall(r"prefs\.(\w+)\(([^,)]*)", source)) == {("getItem", "TOPIC_KEY"), ("setItem", "TOPIC_KEY")}
    assert "http" not in source.replace("http://www.w3.org/2000/svg", "")


def test_pages_never_hand_null_to_replace_children():
    # replaceChildren(null) renders the text "null"; every page goes through put(), which drops it.
    for name in PAGES.values():
        source = DASHBOARD.with_name(name).read_text()
        calls = [line for line in source.splitlines() if ".replaceChildren(" in line]
        assert all("const put" in line or "svg.replaceChildren(...kids)" in line for line in calls), name


async def test_status_reports_lab_tiers_and_agents(tmp_path):
    settings, rt = await make_runtime(tmp_path)
    with TestClient(create_app(settings, runtime=rt)) as c:
        lab = c.get("/status", headers=H).json()["lab"]
        assert set(lab["agents"]) == set(rt.models.routing.agents)
        for role, agent in lab["agents"].items():
            assert agent["model"] == rt.models.routing.agents[role].model and agent["max_tokens"] > 0
        assert set(lab["tiers"]) == set(rt.models.routing.tiers)
