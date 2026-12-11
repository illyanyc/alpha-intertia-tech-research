import json

import httpx
import pytest

from fakes import FakeTurbopuffer, unit
from research.embedder import EmbedderError, HttpEmbedder
from research.epoch_configs import EpochConfig, Source
from research.models import VECTOR_DIM
from research.seed_ingest import chunk_words, html_text, ingest_config, openalex_abstract, valid_text
from research.store import Store


class FakeHttp:
    def __init__(self, routes: dict[str, httpx.Response]) -> None:
        self.routes = routes
        self.calls: list[str] = []

    async def get(self, url: str) -> httpx.Response:
        self.calls.append(url)
        resp = self.routes.get(url, httpx.Response(404))
        resp.request = httpx.Request("GET", url)
        return resp


class FakeDocEmbedder:
    async def embed_documents(self, texts):
        return [unit(i) for i, _ in enumerate(texts)]


def test_chunking_windows_overlap():
    words = [f"w{i}" for i in range(700)]
    chunks = chunk_words(" ".join(words))
    assert [len(c.split()) for c in chunks] == [300, 300, 200]
    assert chunks[1].split()[0] == "w250"
    assert chunk_words("") == []
    assert chunk_words("a b c") == ["a b c"]


def test_html_text_drops_scripts_and_keeps_title():
    title, text = html_text("<html><title>T</title><script>x=1</script><p>Hello  <b>grid</b></p></html>")
    assert title == "T" and text == "Hello grid"


def test_openalex_abstract_reassembles_inverted_index():
    assert openalex_abstract({"oscillations": [1], "Forced": [0], "grow": [2]}) == "Forced oscillations grow"
    assert openalex_abstract(None) == ""


async def test_ingest_config_html_github_doi_abstract_and_gap():
    cfg = EpochConfig(name="cfg-test", corpus="energy-grid", title="t", phenomenon="ppp", sources=[
        Source(key="page", shelf="grid-dynamics", url="https://example.org/paper"),
        Source(key="repo", shelf="grid-dynamics", url="https://github.com/OpenIPSL/OpenIPSL"),
        Source(key="paywalled", shelf="grid-dynamics", doi="10.1109/x"),
        Source(key="missing", shelf="regulation", url="https://example.org/gone.pdf"),
    ])
    http = FakeHttp({
        "https://example.org/paper": httpx.Response(200, html="<title>Forced oscillations</title><p>" + "word " * 400),
        "https://raw.githubusercontent.com/OpenIPSL/OpenIPSL/HEAD/README.md": httpx.Response(200, text="IEEE 39-bus"),
        "https://api.openalex.org/works/doi:10.1109/x": httpx.Response(200, json={
            "display_name": "Large loads", "publication_year": 2026, "best_oa_location": None, "locations": [],
            "abstract_inverted_index": {"Narrow": [0], "bands": [1], "worsen": [2], "oscillations": [3]}}),
    })
    tp = FakeTurbopuffer()
    reports = await ingest_config(cfg, http, FakeDocEmbedder(), Store(tp))
    by_key = {r.key: r for r in reports}
    assert by_key["page"].ok and by_key["page"].rows == 2
    assert by_key["repo"].ok and by_key["repo"].rows == 1
    assert by_key["paywalled"].ok and by_key["paywalled"].modality == "abstract"
    assert not by_key["missing"].ok and by_key["missing"].detail.startswith("gap:")
    rows = tp.namespace("energy-grid").rows
    assert rows["paywalled#0"]["text"] == "Narrow bands worsen oscillations"
    assert rows["paywalled#0"]["modality"] == "abstract" and rows["paywalled#0"]["year"] == 2026
    assert rows["page#0"]["title"] == "Forced oscillations" and rows["page#0"]["shelf"] == "grid-dynamics"


async def test_http_embedder_sends_bearer_and_batches_documents():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request.headers.get("authorization"), body["kind"], len(body["texts"])))
        return httpx.Response(200, json={"vectors": [[0.0] * VECTOR_DIM for _ in body["texts"]]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    emb = HttpEmbedder("https://embedder.example", token="tok-for-test", client=client)
    assert len(await emb.embed_query("q")) == VECTOR_DIM
    assert len(await emb.embed_documents(["d"] * 130)) == 130
    assert seen[0] == ("Bearer tok-for-test", "query", 1)
    assert [n for _, _, n in seen[1:]] == [16] * 8 + [2]


async def test_http_embedder_rejects_bad_shape():
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"vectors": [[0.0]]})))
    with pytest.raises(Exception, match="unexpected shape"):
        await HttpEmbedder("https://e.example", client=client).embed_query("q")


async def test_embedder_failure_on_one_source_is_a_gap_not_an_abort():
    class Broken:
        async def embed_documents(self, texts):
            raise EmbedderError("embedder returned HTTP 503")

    cfg = EpochConfig(name="cfg-test", corpus="energy-grid", title="t", phenomenon="ppp",
                      sources=[Source(key="page", shelf="s", url="https://example.org/p")])
    http = FakeHttp({"https://example.org/p": httpx.Response(200, html="<p>" + "word " * 50)})
    reports = await ingest_config(cfg, http, Broken(), Store(FakeTurbopuffer()))
    assert not reports[0].ok and "embedding failed" in reports[0].detail


async def test_http_embedder_follows_modal_303():
    def handler(request):
        if request.method == "POST":
            return httpx.Response(303, headers={"location": "https://e.example/result?id=1"})
        assert request.headers.get("authorization") == "Bearer t-test"
        return httpx.Response(200, json={"vectors": [[0.0] * VECTOR_DIM]})

    emb = HttpEmbedder("https://e.example", token="t-test")
    emb._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True,
                                    headers={"Authorization": "Bearer t-test"})
    assert len(await emb.embed_query("q")) == VECTOR_DIM


def test_pdf_text_drops_lone_surrogates_and_joins_pairs():
    assert valid_text("x \ud835\udc00 y") == "x \U0001d400 y"
    out = valid_text("bad \ud835 end")
    assert "\ud835" not in out and out.encode("utf-8")


async def test_document_embeds_retry_a_preempted_container(monkeypatch):
    """Modal preemption: the request in flight gets a 500 (or a dropped connection); the retry succeeds."""
    async def no_sleep(_):
        return None

    monkeypatch.setattr("research.embedder.asyncio.sleep", no_sleep)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500)
        if calls["n"] == 2:
            raise httpx.ReadError("connection reset")
        n = len(json.loads(request.content)["texts"])
        return httpx.Response(200, json={"vectors": [unit(0)] * n})

    emb = HttpEmbedder("https://e.example", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert len(await emb.embed_documents(["a", "b"])) == 2 and calls["n"] == 3


async def test_document_embeds_give_up_after_repeated_5xx(monkeypatch):
    async def no_sleep(_):
        return None

    monkeypatch.setattr("research.embedder.asyncio.sleep", no_sleep)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    with pytest.raises(EmbedderError):
        await HttpEmbedder("https://e.example", client=client).embed_documents(["a"])
