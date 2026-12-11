"""The dashboard's topic switch: epochs, rooms, the graph and the Library filter by research topic (corpus)."""

import re
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from research.api import create_app
from research.bulk.jobs import JobStore
from research.chat.models import Conversation
from research.epoch import EpochRecord, EpochSpec
from research.epoch_configs import topics
from research.graph.build import build_graph
from research.graph.service import GraphService
from research.graph.source import JobStoreSource
from research.graph.store import GraphPaths
from test_dashboard import H, make_runtime
from test_graph import meta

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"


def test_topics_put_grid_first_as_primary():
    got = topics()
    assert [(t.corpus, t.label, t.primary) for t in got[:2]] == [
        ("energy-grid", "Grid stability", True), ("world-models", "World models", False)]


def record(epoch_id: str, corpus: str) -> EpochRecord:
    return EpochRecord(epoch_id=epoch_id, spec=EpochSpec(corpus=corpus, phenomenon=f"{corpus} question"),
                       prompt_version=1, git_rev="abc", started_at=datetime(2026, 12, 10, tzinfo=UTC))


async def test_epochs_conversations_and_status_filter_by_topic(tmp_path):
    settings, rt = await make_runtime(tmp_path)
    rt.sink.records.mkdir(parents=True, exist_ok=True)
    for eid, corpus in (("e1", "energy-grid"), ("e2", "world-models")):
        (rt.sink.records / f"{eid}.record.json").write_text(record(eid, corpus).model_dump_json())
    for cid, epoch, policy in (("h1", "e1", None), ("h2", "e2", None), ("r3", None, {"corpus": "world-models"}),
                               ("r4", None, None)):
        await rt.conversations.save_conversation(Conversation(id=cid, kind="room" if cid[0] == "r" else "handoff",
                                                              title=cid, epoch_id=epoch, policy=policy))
    with TestClient(create_app(settings, runtime=rt)) as c:
        status = c.get("/status", headers=H).json()
        assert [t["corpus"] for t in status["topics"]][:2] == ["energy-grid", "world-models"]
        assert {e["epoch_id"] for e in c.get("/epochs", headers=H).json()} == {"e1", "e2"}
        assert [e["epoch_id"] for e in c.get("/epochs?corpus=world-models", headers=H).json()] == ["e2"]
        ids = lambda q: {x["conversation"]["id"] for x in c.get("/chat/conversations" + q, headers=H).json()}  # noqa: E731
        assert ids("") == {"h1", "h2", "r3", "r4"}
        assert ids("?corpus=world-models") == {"h2", "r3"} and ids("?corpus=energy-grid") == {"h1"}
        graph = c.get("/chat/graph?corpus=quantum", headers=H).json()
        assert graph["nodes"] == [] and graph["lanes"] == 0


def test_graph_papers_and_clusters_carry_their_topic(tmp_path):
    jobs = JobStore(tmp_path / "ingest.sqlite")
    grid, wm = jobs.create("grid", "energy-grid", {}, 5.0), jobs.create("wm", "world-models", {}, 5.0)
    g = [meta(f"G{i}", f"Inter-area oscillation damping {i}", [f"G{(i + 1) % 6}", "RG"]) for i in range(6)]
    w = [meta(f"M{i}", f"Video world model latent prediction {i}", [f"M{(i + 1) % 6}", "RM"]) for i in range(6)]
    jobs.add_papers(grid, 0, [(m["openalex_id"], m, 0) for m in g])
    jobs.add_papers(wm, 0, [(m["openalex_id"], m, 0) for m in w])
    for job, ms in ((grid, g), (wm, w)):
        for m in ms:
            jobs.mark(job, m["openalex_id"], "stored")
    jobs.close()
    source = JobStoreSource(tmp_path / "ingest.sqlite")
    assert {wk.corpus for wk in source.works() if wk.work_id.startswith("M")} == {"world-models"}
    paths = GraphPaths(tmp_path)
    build_graph(source, paths, build_id="b1")
    svc = GraphService(paths)
    assert svc.has_corpus()
    every = svc.clusters(50)
    wm_only = svc.clusters(50, corpus="world-models")
    assert wm_only and len(wm_only) < len(every)
    assert all(n.label.startswith("Video") for n in svc.search_nodes("latent", 20, corpus="world-models")
               if n.type == "paper")
    assert not [n for n in svc.search_nodes("damping", 20, corpus="world-models") if n.type == "paper"]
    assert [n for n in svc.search_nodes("damping", 20) if n.type == "paper"]


def test_every_page_wires_the_topic_switch():
    shell = (DASHBOARD / "shell.js").read_text()
    assert 'id: "topic-switch"' in shell and "onTopic" in shell and "loadTopics" in shell
    for page in ("index.html", "chat.html", "graph.html", "library.html"):
        text = (DASHBOARD / page).read_text()
        assert "Shell.loadTopics()" in text and "Shell.onTopic(" in text, page
    assert re.search(r"corpus=.*Shell\.topic\(\)|Shell\.topic\(\).*corpus", (DASHBOARD / "graph.html").read_text(),
                     re.S)


async def test_status_scopes_spend_and_queue_to_a_topic(tmp_path):
    settings, rt = await make_runtime(tmp_path)
    rt.sink.records.mkdir(parents=True, exist_ok=True)
    today = rt.ledger.today()
    for n, (eid, corpus, usd) in enumerate((("20261211T100000Z-a1", "energy-grid", 1.0),
                                            ("20261211T110000Z-b2", "world-models", 2.0))):
        (rt.sink.records / f"{eid}.record.json").write_text(record(eid, corpus).model_dump_json())
        await rt.ledger.db.execute("INSERT INTO epochs (epoch_id, day, started_at) VALUES (?, ?, ?)",
                                   (eid, today.isoformat(), "2026-12-11T10:00:00+00:00"))
        await rt.ledger.db.execute("INSERT INTO ledger (id, epoch_id, model, day, month, usd, state, created_at) "
                                   "VALUES (?, ?, 'm', ?, ?, ?, 'settled', 'x')",
                                   (f"l{n}", eid, today.isoformat(), today.strftime("%Y-%m"), usd))
    await rt.ledger.db.commit()
    with TestClient(create_app(settings, runtime=rt)) as c:
        every = c.get("/status", headers=H).json()
        wm = c.get("/status?corpus=world-models", headers=H).json()
        assert every["spend"]["day_usd"] == 3.0 and every["topic"] is None
        assert wm["spend"] == {"day_usd": 2.0, "month_usd": 2.0} and wm["epochs_today"] == 1
        assert 0 < wm["topic"]["share"] < 1 and wm["topic"]["month_usd"] < wm["caps"]["month_usd"]
        assert c.get("/status?corpus=nope", headers=H).status_code == 400
    assert await rt.ledger.untagged_epochs() == []
