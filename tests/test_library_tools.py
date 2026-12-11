"""Every agent can search every paper namespace and read whole papers (11 Dec 2026: a grid epoch could only see
energy-grid snippets its research step had picked, never a world-models paper or a paper's full text)."""

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from agentfakes import caps, client, prices, routing
from chatfakes import PASS, RoomProvider, say, service
from fakes import FakeEmbedder, FakeTurbopuffer, unit
from research.agents.base import AgentDeps
from research.api import create_app
from research.bulk.registry import DocRegistry
from research.chat.room import RoomRunner, RoomSpec
from research.checks import unmatched_quotes
from research.config import Settings
from research.library_tools import Library, LibraryActions, ReadCall, SearchCall
from research.models import AddItemsRequest, EvidencePack, ItemRow
from research.models_client import ModelClient
from research.prompting import PromptContext, PromptLibrary
from research.spend import SpendLedger
from research.store import Store


async def library_store(tmp_path):
    reg = DocRegistry(tmp_path / "lib.sqlite")
    store = Store(FakeTurbopuffer(), FakeEmbedder(default=1), registry=reg)
    await store.upsert(AddItemsRequest(corpus="energy-grid", source_key="openalex:W1", rows=[
        ItemRow(id="openalex:W1#a", modality="abstract", vector=unit(1), title="Inter-area oscillations",
                text="Inter-area oscillations in large grids and their damping."),
        ItemRow(id="openalex:W1#0", modality="chunk", vector=unit(1), title="Inter-area oscillations",
                text="Power system stabilizers damp inter-area modes.", page=1),
    ]))
    await store.upsert(AddItemsRequest(corpus="world-models", source_key="openalex:W2", rows=[
        ItemRow(id="openalex:W2#a", modality="abstract", vector=unit(1), title="Latent dynamics world models",
                text="World models learn latent dynamics for planning."),
        *[ItemRow(id=f"openalex:W2#{n}", modality="chunk", vector=unit(1), title="Latent dynamics world models",
                  text=f"Section {n}: latent dynamics predict future observations. " * 40, page=n + 1)
          for n in range(6)],
    ]))
    await store.upsert(AddItemsRequest(corpus="world-models", source_key="openalex:W3", rows=[
        ItemRow(id="openalex:W3#a", modality="abstract", vector=unit(1), title="Abstract-only paper",
                text="Abstract-only paper on video prediction."),
    ]))
    reg.upsert("world-models", "openalex:W3", status="wanted", abstract="An abstract held without full text.")
    return store, reg


async def test_search_covers_every_paper_namespace_with_the_topic_first(tmp_path):
    store, _ = await library_store(tmp_path)
    lib = Library(store)
    assert lib.corpora("energy-grid") == ["energy-grid", "world-models"]  # empty leftovers are hidden
    hits = await lib.search(SearchCall(query="dynamics oscillations"), "energy-grid")
    corpora = [h.corpus for h in hits]
    assert set(corpora) == {"energy-grid", "world-models"} and corpora[0] == "energy-grid"
    assert corpora == sorted(corpora, key=lambda c: c != "energy-grid")
    only = await lib.search(SearchCall(query="dynamics", corpora=["world-models"]), "energy-grid")
    assert {h.corpus for h in only} == {"world-models"}


async def test_read_returns_full_text_in_parts_and_abstracts_for_the_rest(tmp_path, monkeypatch):
    monkeypatch.setattr("research.library_tools.READ_PART_TOKENS", 800)
    store, _ = await library_store(tmp_path)
    lib = Library(store)
    paper, hits = await lib.read(ReadCall(id="openalex:W2#4"))  # any hit id names its paper
    assert paper.kind == "full_text" and paper.corpus == "world-models" and paper.parts > 1
    assert paper.text.startswith("[openalex:W2#0]") and all(h.corpus == "world-models" for h in hits)
    last, _ = await lib.read(ReadCall(id="openalex:W2", part=paper.parts - 1))
    assert "[openalex:W2#5]" in last.text and "[openalex:W2#0]" not in last.text
    abstract, ahits = await lib.read(ReadCall(id="openalex:W3"))
    assert abstract.kind == "abstract_only" and abstract.text == "An abstract held without full text."
    assert [h.id for h in ahits] == ["openalex:W3#a"]
    missing, _ = await lib.read(ReadCall(id="openalex:W404"))
    assert missing is None


class Answer(BaseModel):
    answer: str


async def test_an_agent_searches_reads_and_cites_a_world_models_paper_from_a_grid_epoch(tmp_path):
    store, _ = await library_store(tmp_path)
    turns = iter([
        {"answer": "draft", "library_tools": {"searches": [{"query": "latent dynamics"}]}},
        {"answer": "draft 2", "library_tools": {"reads": [{"id": "openalex:W2"}]}},
        {"answer": "final, citing openalex:W2#0"},
    ])
    mc, provider = await client(tmp_path, lambda role, system, user: next(turns))
    traced = []

    async def trace(kind, payload):
        traced.append((kind, payload))

    pack = EvidencePack(corpus="energy-grid", phenomenon="p", support=[], contradict=[], context=[], gaps=[])
    deps = AgentDeps(epoch_id="e1", store=store, models=mc, prompts=PromptLibrary(), library=Library(store),
                     trace_tool=trace, pack_of=lambda: pack)
    out = await deps.call_json("solver", PromptContext(corpus="energy-grid", phenomenon="p"), Answer)
    assert out.answer.startswith("final") and len(provider.calls) == 3
    assert "Library results (round 1" in provider.calls[1]["user"]
    assert "[openalex:W2#0]" in provider.calls[2]["user"]  # the full text reached the agent
    assert "library_tools" not in provider.calls[2]["user"].rsplit("JSON Schema", 1)[-1]  # last call: answer only
    assert [k for k, _ in traced] == ["search", "read"] and traced[1][1]["corpus"] == "world-models"
    assert "openalex:W2#0" in pack.hit_ids() and any(h.corpus == "world-models" for h in pack.context)
    # the cross-namespace sources pass the same quote check as the research step's hits
    assert await unmatched_quotes(pack, store) == []


async def test_without_requests_the_call_is_unchanged(tmp_path):
    store, _ = await library_store(tmp_path)
    mc, provider = await client(tmp_path, lambda role, system, user: {"answer": "ok"})
    deps = AgentDeps(epoch_id="e1", store=store, models=mc, prompts=PromptLibrary(), library=Library(store))
    assert (await deps.call_json("solver", PromptContext(corpus="energy-grid"), Answer)).answer == "ok"
    assert len(provider.calls) == 1 and "library_tools" in provider.calls[0]["user"]


def test_library_actions_are_bounded():
    with pytest.raises(ValueError):
        LibraryActions(searches=[{"query": "q"}] * 5)
    with pytest.raises(ValueError):
        SearchCall(query="q", k=500)


async def test_a_room_member_reads_a_paper_from_another_namespace(tmp_path):
    store, _ = await library_store(tmp_path)

    def script(who, user, n):
        if who == "research" and n == 0:
            return say("let me read it", read="openalex:W2")
        return PASS

    ledger = await SpendLedger(prices(True), caps(), tmp_path / "spend.sqlite").open()
    runner = RoomRunner(ModelClient(ledger, routing(), {"fake": RoomProvider(script)}), PromptLibrary(),
                        await service(tmp_path), store=store)
    spec = RoomSpec(title="t", topic="Do latent world models help grid forecasting?", corpus="energy-grid",
                    participants=[{"name": "research", "role": "research"}, {"name": "solver", "role": "solver"}],
                    max_turns=3)
    await runner.run(await runner.open(spec), spec)
    assert any(h.id == "openalex:W2#0" and h.corpus == "world-models" for h in spec.evidence)


def test_status_lists_the_hidden_leftover_namespaces(tmp_path):
    with TestClient(create_app(Settings(), Store(FakeTurbopuffer()))) as c:
        body = c.get("/healthz").json()
    assert body["hidden_corpora"] == ["negative-energy", "quantum"] and "quantum" in body["corpora"]
    assert json.dumps(body)  # the full map stays for clients; the dashboard filters
