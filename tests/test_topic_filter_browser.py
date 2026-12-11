"""Headless browser check of the sidebar's topic switch: every page and widget follows the selected topic, the
choice survives navigation and reload (URL and local storage), and "All topics" shows both.

Seeds one epoch, spend, conversation, citation, checkpoint, discovery run, ingest job, wanted paper, document and
graph cluster per topic, serves the real API and dashboard with uvicorn, and drives Chromium with Playwright.
Skipped when Playwright or its Chromium is not installed (CI installs both).
"""

import asyncio
import socket
import threading
import time
from datetime import UTC, datetime

import pytest
import uvicorn
from pydantic import SecretStr

from agentfakes import ScriptedProvider, caps, prices, routing, unit
from fakes import FakeEmbedder, FakeTurbopuffer
from research.api import create_app
from research.bulk.jobs import JobStore
from research.bulk.registry import DocRegistry
from research.chat.models import Conversation
from research.citations.models import CitationReport, ClaimCheck, Issue
from research.config import Settings
from research.discovery.models import AddedDoc
from research.epoch import EpochRecord, EpochSpec, UsageLine
from research.graph.build import build_graph
from research.graph.source import JobStoreSource
from research.graph.store import GraphPaths
from research.models import AddItemsRequest, ItemRow
from research.queue import LiveEvent
from research.runtime import build_runtime
from research.selfdev.control import AutonomyStore
from research.store import Store
from test_graph import meta

playwright_api = pytest.importorskip("playwright.sync_api")

TOKEN = "topic-browser-token-123"
TOPICS = {
    "energy-grid": {"epoch": "20261211T100000Z-a1a1a1", "usd": 1.11, "word": "Oscillation", "prefix": "G"},
    "world-models": {"epoch": "20261211T110000Z-b2b2b2", "usd": 2.22, "word": "Worldmodel", "prefix": "M"},
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def seed_files(state):
    """Ingest jobs (one per topic) with core papers, and a graph built from them, before the API opens."""
    jobs = JobStore(state / "ingest.sqlite")
    for corpus, t in TOPICS.items():
        job = jobs.create(f"{t['word']} crawl", corpus, {}, 5.0)
        ms = [meta(f"{t['prefix']}{i}", f"{t['word']} cluster paper {i}", [f"{t['prefix']}{(i + 1) % 6}"])
              for i in range(6)]
        jobs.add_papers(job, 0, [(m["openalex_id"], m, 0) for m in ms])
        for m in ms:
            jobs.mark(job, m["openalex_id"], "stored")
    jobs.close()
    build_graph(JobStoreSource(state / "ingest.sqlite"), GraphPaths(state), build_id="b1")
    autonomy = AutonomyStore(state)
    for t in TOPICS.values():
        autonomy.add_checkpoint("protected_core", f"{t['word']} checkpoint needs Illya",
                                ref=f"{t['epoch']}:protected_core")


async def seed_runtime(state):
    registry = DocRegistry(state / "library.sqlite")
    store = Store(FakeTurbopuffer(), FakeEmbedder(default=1), registry=registry)
    settings = Settings(api_token=SecretStr(TOKEN), state_dir=state, repo_dir=state)
    rt = await build_runtime(settings, store=store, providers={"fake": ScriptedProvider("fake", lambda *a: {})},
                             prices=prices(), caps=caps(), routing=routing())
    rt.sink.records.mkdir(parents=True, exist_ok=True)
    today = rt.ledger.today()
    for n, (corpus, t) in enumerate(TOPICS.items()):
        eid, word = t["epoch"], t["word"]
        await store.upsert(AddItemsRequest(corpus=corpus, source_key=f"{word.lower()}-doc", rows=[
            ItemRow(id=f"{word.lower()}-doc#0", modality="chunk", vector=unit(n + 1), title=f"{word} library document",
                    text=f"{word} text")]))
        registry.upsert(corpus, f"openalex:W{n}9", title=f"{word} wanted paper", status="wanted", hop=0)
        now = datetime.now(UTC)
        usage = [UsageLine(role="pi", model="fake", input_tokens=1, output_tokens=1, cost_usd=t["usd"])]
        record = EpochRecord(epoch_id=eid, spec=EpochSpec(corpus=corpus, phenomenon=f"{word} phenomenon question"),
                             prompt_version=1, git_rev="abc", started_at=now, finished_at=now, outcome="refused",
                             usage=usage)
        (rt.sink.records / f"{eid}.record.json").write_text(record.model_dump_json())
        await rt.ledger.db.execute("INSERT INTO epochs (epoch_id, day, started_at) VALUES (?, ?, ?)",
                                   (eid, today.isoformat(), now.isoformat()))
        await rt.ledger.db.execute(
            "INSERT INTO ledger (id, epoch_id, model, day, month, usd, state, created_at) "
            "VALUES (?, ?, 'fake', ?, ?, ?, 'settled', ?)",
            (f"l{n}", eid, today.isoformat(), today.strftime("%Y-%m"), t["usd"], now.isoformat()))
        await rt.conversations.save_conversation(Conversation(id=f"h{n}", kind="handoff", title=f"{word} handoff",
                                                              epoch_id=eid))
        await rt.citation_db.save_report(CitationReport(
            report_id=f"r{n}", artifact_kind="card", artifact_key=f"{eid}:card", artifact_sha256="x", epoch_id=eid,
            claims=[ClaimCheck(claim_id="card.step:0", text=f"{word} flagged claim",
                               issues=[Issue(code="uncited", severity="warn")])]))
        await rt.discovery.log.start(f"run{n}", corpus, f"{word} query", "dashboard", None, False)
        await rt.discovery.log.add_doc(f"run{n}", corpus, corpus, AddedDoc(
            source_key=f"d{n}", title=f"{word} discovered paper", year=2026, source="arxiv", url=None, license="cc-by",
            modality="abstract", rows=1), "dashboard", datetime.now(UTC).isoformat())
    await rt.ledger.db.commit()
    return settings, rt


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    state = tmp_path_factory.mktemp("state")
    seed_files(state)
    port = free_port()
    holder: dict = {}

    def run():
        async def main():
            settings, rt = await seed_runtime(state)
            app = create_app(settings, runtime=rt)
            srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
            holder["server"] = srv

            async def live_events():
                while not srv.started:  # noqa: ASYNC110 - uvicorn exposes no startup event
                    await asyncio.sleep(0.05)
                for t in TOPICS.values():
                    app.state.manager.events.append(LiveEvent(
                        at=datetime.now(UTC), epoch_id=t["epoch"], kind="stage",
                        payload={"stage": f"{t['word']} live stage"}))

            asyncio.get_running_loop().create_task(live_events())
            await srv.serve()

        asyncio.run(main())

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        srv = holder.get("server")
        if srv is not None and srv.started:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("server did not start")
    yield f"http://127.0.0.1:{port}"
    holder["server"].should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def browser():
    # The droplet's deploy tests have the package but no working driver: sync_playwright() itself fails there
    # ("Connection closed while reading from the driver"), before any browser launch.
    manager = playwright_api.sync_playwright()
    try:
        p = manager.__enter__()
    except Exception as exc:  # noqa: BLE001 - no Playwright driver on this host
        pytest.skip(f"playwright driver unavailable: {exc}")
    try:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001 - no browser on this host (the droplet's offline tests)
            pytest.skip(f"chromium not installed: {exc}")
        yield b
        b.close()
    finally:
        manager.__exit__(None, None, None)


# (page path and section, element id, what must appear for the topic). A widget passes when it shows its topic's
# marker and not the other topic's.
WIDGETS = [
    ("/#overview", "kpis", "$usd"), ("/#overview", "ov-live", "word live stage"), ("/#overview", "ov-epochs", "epoch"),
    ("/#overview", "ov-attention", "word checkpoint"), ("/#epochs", "epochs", "epoch"),
    ("/#epochs", "events", "word live stage"), ("/#lab", "lab-presets", "title"),
    ("/#discovery", "discovery", "word discovered paper"), ("/#citations", "citations", "word flagged claim"),
    ("/#autonomy", "auto-checkpoints", "word checkpoint"), ("/#spend", "spend", "$usd"),
    ("/chat#conversations", "list", "word handoff"), ("/library#documents", "docs", "word library document"),
    ("/library#documents", "per-corpus", "corpus"), ("/library#wanted", "wanted", "word wanted paper"),
    ("/library#ingest", "jobs", "word crawl"), ("/graph#graph", "clusters", "lword"),
]
TITLES = {"energy-grid": "Stability certificates", "world-models": "How to build and train"}


def marker(spec: str, corpus: str) -> str:
    t = TOPICS[corpus]
    subs = [("lword", t["word"].lower()), ("$usd", f"${t['usd']:.2f}"), ("word", t["word"]), ("epoch", t["epoch"]),
            ("title", TITLES[corpus]), ("corpus", f"({corpus})")]
    for key, value in subs:
        spec = spec.replace(key, value)
    return spec


def open_page(browser, base, path, topic=None, context=None):
    ctx = context or browser.new_context(viewport={"width": 1400, "height": 1000})
    ctx.add_init_script(f"sessionStorage.setItem('research-token', '{TOKEN}')")
    page = ctx.new_page()
    url = base + (path.replace("#", f"?topic={topic}#", 1) if topic else path)
    page.goto(url)
    page.wait_for_selector("#topic-switch option[value='world-models']", state="attached", timeout=15000)
    return ctx, page


def text_of(page, element_id, expect, timeout=15000):
    page.wait_for_function("([id, s]) => (document.getElementById(id)?.innerText || '').includes(s)",
                           arg=[element_id, expect], timeout=timeout)
    return page.locator(f"#{element_id}").inner_text()


@pytest.mark.parametrize(("path", "element_id", "spec"), WIDGETS)
def test_each_widget_follows_the_topic_switch(server, browser, path, element_id, spec):
    ctx, page = open_page(browser, server, path, topic="energy-grid")
    grid = text_of(page, element_id, marker(spec, "energy-grid"))
    assert marker(spec, "world-models") not in grid, (element_id, grid[:300])
    page.select_option("#topic-switch", "world-models")
    wm = text_of(page, element_id, marker(spec, "world-models"))
    assert marker(spec, "energy-grid") not in wm and wm != grid, (element_id, wm[:300])
    page.select_option("#topic-switch", "")  # All topics: both topics' data, and spend is the sum
    if spec == "$usd":
        text_of(page, element_id, "$3.33")
    else:
        text_of(page, element_id, marker(spec, "world-models"))
        text_of(page, element_id, marker(spec, "energy-grid"))
    ctx.close()


def test_search_and_queue_default_to_the_topic(server, browser):
    ctx, page = open_page(browser, server, "/#search", topic="world-models")
    page.wait_for_function("document.getElementById('s-corpus').value === 'world-models'", timeout=15000)
    page.select_option("#topic-switch", "energy-grid")
    page.wait_for_function("document.getElementById('s-corpus').value === 'energy-grid'", timeout=15000)
    assert page.eval_on_selector("#corpus", "e => e.value") == "energy-grid"
    ctx.close()


def test_choice_survives_navigation_and_reload_via_url_and_local_storage(server, browser):
    ctx, page = open_page(browser, server, "/#overview")
    page.select_option("#topic-switch", "world-models")
    assert "topic=world-models" in page.url
    assert page.evaluate("localStorage.getItem('research-topic')") == "world-models"
    page.click("a.nav-item[data-key='library']")
    page.wait_for_url("**/library?topic=world-models#documents")
    text_of(page, "docs", "Worldmodel library document")
    page.goto(server + "/chat#conversations")  # no ?topic=: local storage restores it, and the URL gets it back
    text_of(page, "list", "Worldmodel handoff")
    assert "topic=world-models" in page.url and page.eval_on_selector("#topic-switch", "e => e.value") == "world-models"
    page.reload()
    text_of(page, "list", "Worldmodel handoff")
    assert "Oscillation handoff" not in page.locator("#list").inner_text()
    page.select_option("#topic-switch", "")
    text_of(page, "list", "Oscillation handoff")
    assert "topic=" not in page.url and page.evaluate("localStorage.getItem('research-topic')") == ""
    ctx.close()
