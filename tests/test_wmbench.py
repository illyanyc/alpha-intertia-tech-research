"""The world-models reference pack: licensed data cards, agenda benchmarks that retrieval always reaches, probes."""

import json
import re
import sys

import numpy as np
import pytest

from agentfakes import client, unit
from fakes import FakeEmbedder, FakeTurbopuffer
from research.agents.base import AgentDeps
from research.agents.research import run_research
from research.epoch_configs import EPOCHS_DIR, load_config
from research.models import AddItemsRequest, ItemRow
from research.prompting import PromptLibrary
from research.refdata import catalog_for, job_files_for, named_sources, pack_for
from research.sandbox import JobSpec, NotebookRun, notebook_json
from research.seed_ingest import pack_config, read_markdown
from research.store import Store
from test_sandbox import unsafe_client

PACK = pack_for("world-models")
sys.path.insert(0, str(PACK.root))
import wmbench as wb  # noqa: E402 - the pack's package, importable once its root is on the path

CONFIG = load_config(EPOCHS_DIR / "world-models-001.toml")


def test_pack_is_found_with_its_catalog():
    assert PACK.package == "wmbench"
    assert "import wmbench as wb" in catalog_for("world-models") and "IntPhys 2" in PACK.catalog


def test_every_source_has_a_license_url_and_card_and_benchmarks_cite_known_sources():
    sources = {s.key: s for s in PACK.sources()}
    assert len(sources) == len(PACK.sources())
    for s in sources.values():
        assert s.license and s.url, s.key
        if s.path:
            assert (PACK.root / s.path).exists(), s.path
            assert "## License" in (PACK.root / s.path).read_text(), s.path
    seeded = {s.key for s in CONFIG.sources}
    for s in sources.values():
        assert s.ingest == (s.key not in seeded), s.key  # seeds are not ingested twice
    cited = {k for b in wb.benchmarks().values() for k in b["sources"]}
    assert cited <= set(sources), cited - set(sources)
    assert set(wb.sources()) == set(sources)
    for b in wb.benchmarks().values():
        assert b["license"] and isinstance(b["redistributable"], bool), b["id"]


def test_restrictive_licenses_are_recorded_and_nothing_restricted_is_shipped():
    bm = wb.benchmarks()
    assert not bm["ssv2"]["redistributable"] and "Research Use" in bm["ssv2"]["license"]
    assert not bm["intphys2"]["redistributable"] and "evaluation" in bm["intphys2"]["license"]
    shipped = job_files_for("world-models")
    assert set(shipped) == {"wmbench/__init__.py", "wmbench/data/benchmarks.json", "wmbench/data/sources.toml"}


def test_every_agenda_benchmark_resolves_to_a_data_card():
    """The PR #58 path: whatever queries the model writes, a named benchmark's card reaches the evidence pack."""
    for q in CONFIG.agenda:
        for name in q.benchmarks:
            assert named_sources("world-models", name), (q.id, name)
        assert named_sources("world-models", CONFIG.spec(int(q.id.split("-")[1]) - 1).phenomenon), q.id
    keys = [s.key for s in named_sources("world-models", CONFIG.spec(0).phenomenon)]
    assert {"wmbench-intphys2", "wmbench-physion", "wmbench-ssv2"} <= set(keys)
    assert [s.key for s in named_sources("world-models", "BABILong at 1M tokens")] == ["wmbench-babilong"]
    assert named_sources("world-models", "ARC-AGI-2 pass@2")[0].key == "wmbench-arc-agi"
    assert named_sources("energy-grid", "IntPhys 2") == []


def test_cards_split_into_sections():
    card = "wmbench-intphys2"
    src = next(s for s in pack_config("world-models").sources if s.key == card)
    doc = read_markdown(src)
    assert doc.pages[0].text.startswith("## What it is") and "96.44%" in " ".join(p.text for p in doc.pages)


def _surprise(frames: np.ndarray, visible: np.ndarray, occluder=(0.4, 0.6)) -> np.ndarray:
    """A constant-velocity tracker: a line fitted to the sightings before the occluder predicts the later ones;
    surprise is the largest miss, and an exit the line predicts but that never comes counts as a full miss."""
    n, k, steps, width = frames.shape
    out = np.zeros((n, k))
    for i in range(n):
        for j in range(k):
            seen = [(t, (np.argmax(frames[i, j, t] == 1.0) + 0.5) / width) for t in range(steps) if visible[i, j, t]]
            before = [(t, x) for t, x in seen if x < occluder[0]]
            after = [(t, x) for t, x in seen if x > occluder[1]]
            if len(before) < 3:
                out[i, j] = 1.0
                continue
            slope, icpt = np.polyfit([t for t, _ in before], [x for _, x in before], 1)
            exits = icpt + slope * (steps - 1) > occluder[1] + 2 / width
            miss = max((abs(x - (icpt + slope * t)) for t, x in after), default=1.0 if exits else 0.0)
            out[i, j] = miss
    return out


@pytest.mark.parametrize("concept", ["permanence", "continuity"])
def test_voe_probe_separates_impossible_clips_and_the_null_does_not(concept):
    pairs = wb.voe_pairs(60, concept=concept, seed=1)
    assert pairs.frames.shape == (60, 2, 40, 32)
    s = _surprise(pairs.frames, pairs.visible)
    assert wb.pairwise_accuracy(s[:, 0], s[:, 1]) > 0.9
    if concept == "permanence":  # a continuity jump also shifts where the object is, which no time shuffle hides
        shuffled = wb.shuffled_time(pairs.frames, seed=2)
        s0 = _surprise(shuffled, shuffled.max(-1) == 1.0)
        assert wb.pairwise_accuracy(s0[:, 0], s0[:, 1]) < 0.8
    assert wb.pairwise_accuracy(np.zeros(4), np.zeros(4)) == 0.5


def test_memory_designs_order_by_delay():
    stream = wb.episodic_stream(64, delays=[1, 8, 64, 512], seed=0)
    window, store, matrix = (wb.recall_window(stream, 16), wb.recall_store(stream, 128),
                             wb.recall_matrix(stream, 64))
    assert window[1] == 1.0 and window[512] < 0.3
    assert store[512] < store[64] == 1.0
    assert matrix[1] > 0.8 and matrix[512] < 0.5 and wb.recall_matrix(stream, 64, decay=1.0)[512] > matrix[512]
    assert wb.training_flops(1e9, 2e10) == pytest.approx(1.2e20)


async def test_package_imports_inside_a_sandbox_job(tmp_path):
    nb = notebook_json(["import json\nimport wmbench as wb",
                        "p = wb.voe_pairs(8, seed=0)\nc = wb.benchmark('intphys2')['chance']\n"
                        "print(json.dumps({'n': int(p.frames.shape[0]), 'chance': c}))"])
    res = await unsafe_client(tmp_path).run(JobSpec(kind="notebook", entry="m.ipynb",
                                                    files={**job_files_for("world-models"), "m.ipynb": nb},
                                                    runs=[NotebookRun(inputs={})], timeout_s=60))
    assert res.ok, res.runs[0].stderr if res.runs else res.error
    assert json.loads(res.runs[0].stdout.strip().splitlines()[-1]) == {"n": 8, "chance": 0.5}


async def wm_store() -> Store:
    store = Store(FakeTurbopuffer(), FakeEmbedder(default=1))
    for n, src in enumerate(s for s in PACK.sources() if s.path):
        text = (PACK.root / src.path).read_text()
        paras = [p for p in text.split("\n\n") if p.strip() and not p.startswith("#")][:3]
        await store.upsert(AddItemsRequest(corpus="world-models", source_key=src.key, rows=[
            ItemRow(id=f"{src.key}#{i}", modality="chunk", vector=unit(n + 1), title=src.title, text=p[:1500])
            for i, p in enumerate(paras)]))
    for i in range(6):
        await store.upsert(AddItemsRequest(corpus="world-models", source_key=f"openalex:W{i}", rows=[
            ItemRow(id=f"openalex:W{i}#0", modality="chunk", vector=unit(30 + i), title=f"Video world model {i}",
                    text="Latent prediction for self-supervised video world models and planning.")]))
    return store


async def test_research_step_puts_the_named_benchmark_cards_in_the_pack(tmp_path):
    def respond(role, system, user):
        if "Step 1 of 2" in user:
            return {"queries": ["self-supervised video world model latent prediction"]}
        ids = re.findall(r'"id":\s*"([^"]+)"', user)
        return {"support": [i for i in ids if i.startswith("openalex:")][:2], "context": [], "contradict": [],
                "gaps": []}

    models, _ = await client(tmp_path, respond)
    deps = AgentDeps(epoch_id="e", store=await wm_store(), models=models, prompts=PromptLibrary())
    spec = CONFIG.spec(0)
    pack = await run_research(deps, "world-models", spec.phenomenon)
    ids = [h.id for h in pack.support + pack.contradict + pack.context]
    for key in ("wmbench-intphys2", "wmbench-physion", "wmbench-ssv2"):
        assert any(i.startswith(key + "#") for i in ids), (key, ids)
