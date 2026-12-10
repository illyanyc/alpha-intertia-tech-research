import httpx
import pytest
from pydantic import ValidationError
from turbopuffer import NotFoundError

from fakes import FakeEmbedder, FakeTurbopuffer, mix, unit
from research.models import AddItemsRequest, ItemRow, SearchFilters, SearchRequest
from research.store import Store, batch_rows, build_filters, rrf


def row(id_: str, modality: str = "chunk", vec: int = 1, **kw) -> ItemRow:
    return ItemRow(id=id_, modality=modality, vector=unit(vec), **kw)


@pytest.fixture
def tp() -> FakeTurbopuffer:
    return FakeTurbopuffer()


def test_corpus_maps_to_named_namespaces(tp):
    store = Store(tp)
    assert store.namespace_name("negative-energy") == "negative-energy"
    assert store.namespace_name("quantum") == "quantum-compute"
    assert store.memory_namespace_name == "agent-memory"
    assert Store(tp, namespace_prefix="staging-").namespace_name("quantum") == "staging-quantum-compute"


async def test_upsert_is_idempotent_and_drops_stale_ids(tp):
    store = Store(tp)
    first = AddItemsRequest(
        corpus="negative-energy",
        source_key="ford1995",
        shelf="negative-energy",
        rows=[row("ford1995#0", text="a"), row("ford1995#1", text="b"), row("ford1995#2", text="c")],
    )
    await store.upsert(first)
    await store.upsert(first)
    ns = tp.namespace("negative-energy")
    assert sorted(ns.rows) == ["ford1995#0", "ford1995#1", "ford1995#2"]

    shorter = first.model_copy(update={"rows": [row("ford1995#0", text="a2")]})
    resp = await store.upsert(shorter)
    assert resp.ids == ["ford1995#0"]
    assert sorted(ns.rows) == ["ford1995#0"]
    assert ns.rows["ford1995#0"]["text"] == "a2"
    assert ns.rows["ford1995#0"]["key"] == "ford1995"
    assert ns.rows["ford1995#0"]["shelf"] == "negative-energy"
    assert "ingested_at" in ns.rows["ford1995#0"]


async def test_upsert_never_touches_other_sources(tp):
    store = Store(tp)
    await store.upsert(AddItemsRequest(corpus="quantum", source_key="a", rows=[row("a#0")]))
    await store.upsert(AddItemsRequest(corpus="quantum", source_key="b", rows=[row("b#0")]))
    assert sorted(tp.namespace("quantum-compute").rows) == ["a#0", "b#0"]
    assert tp.namespace("negative-energy").rows == {}


def test_request_rejects_foreign_ids_and_bad_dims():
    with pytest.raises(ValidationError):
        AddItemsRequest(corpus="quantum", source_key="a", rows=[row("b#0")])
    with pytest.raises(ValidationError):
        ItemRow(id="a#0", modality="chunk", vector=[0.0] * 10)


def test_figure_caption_becomes_uniform_text():
    r = row("p#f1", modality="figure", caption="Energy density of the Alcubierre metric")
    assert r.text == "Energy density of the Alcubierre metric"


def test_batches_split_near_target():
    rows = [{"id": str(i), "text": "x" * 100} for i in range(50)]
    batches = batch_rows(rows, target_bytes=1000)
    assert sum(len(b) for b in batches) == 50
    assert len(batches) > 1


def test_rrf_rewards_agreement():
    scores = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert scores["a"] == scores["b"]
    assert scores["a"] > scores["c"] > 0
    assert scores["d"] < scores["a"]


def test_filters_compile():
    assert build_filters(SearchFilters()) is None
    f = build_filters(SearchFilters(modality=["figure"], year_min=1990))
    assert f == ("And", [("modality", "In", ["figure"]), ("year", "Gte", 1990)])


async def test_hybrid_search_fuses_bm25_and_ann(tp):
    q = unit(5)
    store = Store(tp, FakeEmbedder({"quantum inequalities": q}))
    await store.upsert(
        AddItemsRequest(
            corpus="negative-energy",
            source_key="ford",
            rows=[
                row("ford#0", vec=5, title="Ford and Roman", text="quantum inequalities bound negative energy",
                    doi="10.1103/x", page=3),
                row("ford#1", vec=9, text="unrelated cavity text", page=4),
            ],
        )
    )
    await store.upsert(
        AddItemsRequest(corpus="negative-energy", source_key="other",
                        rows=[row("other#0", vec=7, text="quantum inequalities in curved spacetime")])
    )
    resp = await store.search(SearchRequest(corpus="negative-energy", query="quantum inequalities", k=3))
    assert resp.vector_leg is True
    assert resp.hits[0].id == "ford#0"
    top = resp.hits[0]
    assert top.citation == "doi:10.1103/x"
    assert top.locator == "p. 3"
    assert top.corpus == "negative-energy"
    assert "quantum inequalities" in top.quote


async def test_search_without_embedder_is_bm25_only(tp):
    store = Store(tp)
    await store.upsert(AddItemsRequest(corpus="quantum", source_key="s",
                                       rows=[row("s#0", text="surface code threshold")]))
    resp = await store.search(SearchRequest(corpus="quantum", query="surface code"))
    assert resp.vector_leg is False
    assert [h.id for h in resp.hits] == ["s#0"]


async def test_search_respects_modality_filter(tp):
    store = Store(tp, FakeEmbedder(default=1))
    await store.upsert(AddItemsRequest(corpus="quantum", source_key="p", rows=[
        row("p#0", text="qubit"), row("p#f0", modality="figure", caption="qubit layout"),
    ]))
    resp = await store.search(SearchRequest(corpus="quantum", query="qubit",
                                            filters=SearchFilters(modality=["figure"])))
    assert [h.modality for h in resp.hits] == ["figure"]


async def test_visual_rescore_uses_text_cosine_plus_four_image_cosine(tp):
    q = unit(1)
    store = Store(tp, FakeEmbedder({"warp drive energy density": q}))
    # Figure A: weaker image match but its page text matches the query strongly.
    # Figure B: slightly better image match, no supporting text on its page.
    await store.upsert(AddItemsRequest(corpus="negative-energy", source_key="alc", rows=[
        ItemRow(id="alc#0", modality="chunk", vector=q, text="body", page=2),
        ItemRow(id="alc#f0", modality="figure", vector=mix(q, unit(2), 0.30), caption="plot", page=2),
        ItemRow(id="alc#f1", modality="figure", vector=mix(q, unit(3), 0.34), caption="plot", page=9),
    ]))
    resp = await store.search(SearchRequest(
        corpus="negative-energy", query="warp drive energy density", visual=True,
        filters=SearchFilters(modality=["figure"]),
    ))
    ids = [h.id for h in resp.hits]
    assert ids[:2] == ["alc#f0", "alc#f1"]
    assert resp.hits[0].score > 1.0  # text cosine (1.0) + 4 x image cosine
    assert resp.hits[1].score < resp.hits[0].score


async def test_get_and_warm(tp):
    store = Store(tp)
    await store.upsert(AddItemsRequest(corpus="quantum", source_key="z", rows=[row("z#0", text="t")]))
    rec = await store.get("quantum", "z#0")
    assert rec is not None and rec.attributes["text"] == "t"
    assert "vector" not in rec.attributes
    assert await store.get("quantum", "missing#0") is None
    names = await store.warm()
    assert set(names) == {"negative-energy", "quantum-compute", "energy-grid", "world-models", "agent-memory"}
    assert tp.namespace("agent-memory").warmed == 1


async def test_never_written_namespace_reads_as_empty():
    class Missing(FakeTurbopuffer):
        def namespace(self, namespace):
            ns = super().namespace(namespace)

            async def boom(**kw):
                request = httpx.Request("POST", "https://example.invalid")
                raise NotFoundError("namespace not found", response=httpx.Response(404, request=request), body=None)

            ns.query = boom
            ns.multi_query = boom
            return ns

    store = Store(Missing(), FakeEmbedder())
    resp = await store.search(SearchRequest(corpus="energy-grid", query="oscillation"))
    assert resp.hits == []
    assert await store.get("energy-grid", "x#0") is None
    assert await store.has_rows("energy-grid") is False


async def test_warm_skips_namespaces_that_do_not_exist_yet():
    class Partial(FakeTurbopuffer):
        def namespace(self, namespace):
            ns = super().namespace(namespace)
            if namespace == "agent-memory":
                async def missing(**kw):
                    request = httpx.Request("POST", "https://example.invalid")
                    raise NotFoundError("not found", response=httpx.Response(404, request=request), body=None)
                ns.hint_cache_warm = missing
            return ns

    names = await Store(Partial()).warm()
    assert "agent-memory" not in names and "negative-energy" in names
