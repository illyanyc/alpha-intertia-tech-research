"""Search hits say why they ranked: query-term spans, the closest sentences, and the scores behind the rank."""

from fastapi.testclient import TestClient
from pydantic import SecretStr

from fakes import FakeEmbedder, FakeTurbopuffer, unit
from research.api import create_app
from research.config import Settings
from research.library_tools import trace_hit
from research.match import percent, query_terms, sentence_bounds, stem, term_spans
from research.models import AddItemsRequest, ItemRow, SearchRequest
from research.store import Store

QUERY = "inter-area oscillation damping"
TEXT = ("Grid operators schedule maintenance in spring. Power system stabilizers damp the inter-area "
        "oscillations between regions. Damping ratios below 5% are a warning.")
CLOSEST = "Power system stabilizers damp the inter-area oscillations between regions."


def test_terms_are_marked_exact_or_by_stem():
    assert query_terms("How do the inter-area oscillations damp?") == ["inter-area", "oscillations", "damp"]
    assert stem("oscillations") == stem("oscillation") and stem("damping") == stem("damped")
    spans = term_spans(TEXT, QUERY)
    words = {(TEXT[s.start:s.end], s.kind) for s in spans}
    assert ("inter-area", "exact") in words and ("Damping", "exact") in words
    assert ("oscillations", "stem") in words
    assert ("maintenance", "stem") not in words and ("spring", "exact") not in words


def test_sentences_and_percent():
    bounds = sentence_bounds(TEXT)
    assert [TEXT[s:e] for s, e in bounds][1] == CLOSEST and len(bounds) == 3
    assert percent(0.734) == 73.4 and percent(-0.2) == 0.0 and percent(None) is None


async def store_with_text():
    store = Store(FakeTurbopuffer(), FakeEmbedder(table={QUERY: unit(1), CLOSEST: unit(1)}, default=5))
    await store.upsert(AddItemsRequest(corpus="energy-grid", source_key="s1", rows=[
        ItemRow(id="s1#0", modality="chunk", vector=unit(1), title="Damping of inter-area modes", text=TEXT, page=1),
    ]))
    return store


async def test_every_hit_carries_its_scores_and_term_spans():
    store = await store_with_text()
    hit = (await store.search(SearchRequest(corpus="energy-grid", query=QUERY))).hits[0]
    m = hit.match
    assert m.cosine is not None and m.bm25 is not None and m.bm25_rank == 1 and m.vector_rank == 1
    assert m.fused == round(hit.score, 6) and m.percent == percent(m.cosine)
    assert {s.term for s in m.terms} >= {"inter-area", "damping"} and m.sentences == []  # no explain: no embedding
    traced = trace_hit(hit)  # what an agent's trace records for the hit
    assert traced["cosine"] == m.cosine and "damping" in traced["terms"]


async def test_explain_scores_the_returned_hits_sentences_in_one_call():
    store = await store_with_text()
    embedder = store._embedder
    before = len(embedder.documents)
    hit = (await store.search(SearchRequest(corpus="energy-grid", query=QUERY, explain=True))).hits[0]
    assert len(embedder.documents) - before == 3  # the hit's three sentences, one batch
    best = [s for s in hit.match.sentences if s.best]
    assert [hit.quote[s.start:s.end] for s in best] == [CLOSEST] and best[0].similarity > 0.99


def test_the_search_api_returns_the_match():
    settings = Settings(api_token=SecretStr("t-match-123"))
    store = Store(FakeTurbopuffer(), FakeEmbedder(default=1))
    with TestClient(create_app(settings, store)) as c:
        c.post("/items", headers={"Authorization": "Bearer t-match-123"}, json={
            "corpus": "energy-grid", "source_key": "s1",
            "rows": [{"id": "s1#0", "modality": "chunk", "vector": unit(1), "title": "t", "text": TEXT, "page": 1}]})
        r = c.post("/search", headers={"Authorization": "Bearer t-match-123"},
                   json={"corpus": "energy-grid", "query": QUERY, "explain": True}).json()
    m = r["hits"][0]["match"]
    assert {"cosine", "bm25", "fused", "percent", "terms", "sentences", "visual"} <= set(m)
    assert m["terms"] and m["sentences"]
