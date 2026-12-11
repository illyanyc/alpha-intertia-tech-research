"""Library page and its client seam. No network: Turbopuffer is the in-memory fake and the fixed library/ingest
shape is served by a mock ``LibraryClient``."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from fakes import FakeEmbedder, FakeTurbopuffer, unit
from research.api import LIBRARY_CSP, create_app
from research.config import Settings
from research.discovery.log import DiscoveryLog
from research.discovery.models import AddedDoc, DiscoverResult
from research.epoch import EpochRecord, EpochSpec
from research.library import JobActionRefused, LibraryClient, RawFile, StoreLibraryClient, store_client
from research.library.models import (
    Chunk,
    DocumentDetail,
    DocumentPage,
    DocumentQuery,
    DocumentSummary,
    HopCounts,
    JobSpend,
    JobSummary,
    RawInfo,
    WantedItem,
    WantedPage,
)
from research.models import AddItemsRequest, EvidencePack, Hit, ItemRow
from research.store import Store
from test_dashboard import H as DASH_H
from test_dashboard import make_runtime

TOKEN = "library-token-123456"
H = {"Authorization": f"Bearer {TOKEN}"}
PAGE = Path(__file__).resolve().parents[1] / "dashboard" / "library.html"
PDF = b"%PDF-1.4\n% fake pdf body\n" + b"x" * 70_000


# --------------------------------------------------------------------------- mock of the fixed shape


def summary(doc_id: str, **kw) -> DocumentSummary:
    base = dict(doc_id=doc_id, corpus="energy-grid", title=f"Title {doc_id}", year=2021, doi=None, url=None,
                authors=["A. Author"], venue="IEEE TPWRS", kind="bulk", hop=1, status="indexed", modality="chunk",
                rows=12, license="cc-by", oa_status="gold", raw=None, ingested_at="2026-12-09T15:00:00+00:00")
    return DocumentSummary(**{**base, **kw})


class MockLibrary:
    """Speaks exactly the shape in internal/library-api.md."""

    def __init__(self) -> None:
        raw = RawInfo(key="raw/energy-grid/openalex_W1.pdf", sha256="ab" * 32, size=len(PDF),
                      content_type="application/pdf")
        self.docs = [summary("openalex:W1", raw=raw, doi="10.1109/tpwrs.2020.1"),
                     summary("nerc-large-loads-whitepaper", kind="seed", hop=None, license=None),
                     *[summary(f"openalex:W{i}") for i in range(2, 130)]]
        self.job_state = JobSummary(
            job_id="job1", name="energy-grid bulk", corpus="energy-grid", status="running", phase="hop1",
            counts={"0": HopCounts(discovered=100, kept=60, pruned=40, fetched=50, wanted=10, embedded=50, stored=50),
                    "1": HopCounts(discovered=900, kept=300, fetched=120, wanted=80, stored=100, failed=3)},
            spend=JobSpend(modal_usd=0.4, turbopuffer_usd=0.1, openalex_usd=0.02, total_usd=0.52, cap_usd=5.0),
            started_at="2026-12-09T14:00:00+00:00", updated_at="2026-12-09T15:00:00+00:00")
        self.wanted_items = [WantedItem(doc_id=f"doi:10.1/{i}", doi=f"10.1/{i}", title=f"Paywalled {i}", year=2019,
                                        hop=1, cited_by_kept=7 - i % 7) for i in range(75)]

    async def list_documents(self, query: DocumentQuery) -> DocumentPage:
        docs = [d for d in self.docs if (not query.kind or d.kind == query.kind)
                and (query.has_raw is None or (d.raw is not None) == query.has_raw)
                and query.q.lower() in d.title.lower()]
        start = int(query.cursor or 0)
        end = start + query.limit
        return DocumentPage(items=docs[start:end], next_cursor=str(end) if end < len(docs) else None, total=len(docs))

    async def get_document(self, doc_id, corpus, include_vectors=False):
        found = next((d for d in self.docs if d.doc_id == doc_id), None)
        if found is None:
            return None
        chunks = [Chunk(id=f"{doc_id}#{n}", modality="chunk", page=n + 1, text=f"chunk {n}", vector_dim=768,
                        vector=unit(n) if include_vectors else None) for n in range(3)]
        return DocumentDetail(**found.model_dump(), abstract="An abstract.", openalex_id="W1", cited_by=4,
                              source_url="https://example.org/paper", chunks=chunks)

    async def raw(self, doc_id, corpus):
        if doc_id != "openalex:W1":
            return None

        async def body() -> AsyncIterator[bytes]:
            for i in range(0, len(PDF), 65536):
                yield PDF[i:i + 65536]
        return RawFile(filename="openalex_W1.pdf", content_type="application/pdf", size=len(PDF), body=body())

    async def jobs(self):
        return [self.job_state]

    async def job(self, job_id):
        return self.job_state if job_id == "job1" else None

    async def pause_job(self, job_id):
        if self.job_state.status != "running":
            raise JobActionRefused("not running")
        self.job_state = self.job_state.model_copy(update={"status": "paused"})
        return self.job_state

    async def resume_job(self, job_id):
        self.job_state = self.job_state.model_copy(update={"status": "running"})
        return self.job_state

    async def wanted(self, corpus, hop, limit, cursor):
        start = int(cursor or 0)
        end = start + limit
        items = self.wanted_items[start:end]
        return WantedPage(items=items, next_cursor=str(end) if end < len(self.wanted_items) else None,
                          total=len(self.wanted_items))


def test_mock_satisfies_the_protocol():
    lib: LibraryClient = MockLibrary()
    assert lib is not None


@pytest.fixture
def mock_client():
    store = Store(FakeTurbopuffer(), FakeEmbedder(default=4))
    with TestClient(create_app(Settings(api_token=SecretStr(TOKEN)), store, library=MockLibrary())) as c:
        yield c


def test_every_library_route_needs_the_token(mock_client):
    for path in ["/library/documents", "/library/documents/x", "/library/documents/x/raw", "/ingest/jobs",
                 "/ingest/wanted", "/library/stats", "/library/search?q=x", "/library/citations?doc_id=x"]:
        assert mock_client.get(path).status_code == 401, path
    assert mock_client.post("/ingest/jobs/job1/pause").status_code == 401


def test_documents_page_through_with_the_fixed_shape(mock_client):
    first = mock_client.get("/library/documents", params={"limit": 50}, headers=H).json()
    assert set(first) == {"items", "next_cursor", "total"} and first["total"] == 130 and len(first["items"]) == 50
    assert set(first["items"][0]) == set(DocumentSummary.model_fields)
    second = mock_client.get("/library/documents", params={"limit": 50, "cursor": first["next_cursor"]},
                             headers=H).json()
    assert second["items"][0]["doc_id"] != first["items"][0]["doc_id"]
    raw_only = mock_client.get("/library/documents", params={"has_raw": "true"}, headers=H).json()
    assert [d["doc_id"] for d in raw_only["items"]] == ["openalex:W1"]
    assert raw_only["items"][0]["raw"]["content_type"] == "application/pdf"
    seeds = mock_client.get("/library/documents", params={"kind": "seed"}, headers=H).json()
    assert seeds["total"] == 1
    assert mock_client.get("/library/documents", params={"limit": 201}, headers=H).status_code == 422
    assert mock_client.get("/library/documents", params={"corpus": "nope"}, headers=H).status_code == 422


def test_document_detail_and_raw_stream_through_the_api(mock_client):
    path = "/library/documents/" + quote("openalex:W1", safe="")
    d = mock_client.get(path, params={"corpus": "energy-grid"}, headers=H).json()
    assert d["abstract"] == "An abstract." and [c["id"] for c in d["chunks"]] == [f"openalex:W1#{n}" for n in range(3)]
    assert d["chunks"][0]["vector"] is None
    with_vec = mock_client.get(path, params={"include_vectors": "true"}, headers=H).json()
    assert len(with_vec["chunks"][0]["vector"]) == 768
    r = mock_client.get(path + "/raw", params={"corpus": "energy-grid"}, headers=H)
    assert r.status_code == 200 and r.content == PDF
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"].startswith("inline")
    assert r.headers["x-content-type-options"] == "nosniff" and "sandbox" in r.headers["content-security-policy"]
    assert "no-store" in r.headers["cache-control"]
    assert mock_client.get(path + "/raw", params={"mode": "url"}, headers=H).status_code == 400
    unknown = "/library/documents/" + quote("doi:10.1103/nothing", safe="")
    assert mock_client.get(unknown, headers=H).status_code == 404
    assert mock_client.get(unknown + "/raw", headers=H).status_code == 404


def test_jobs_pause_resume_and_wanted(mock_client):
    jobs = mock_client.get("/ingest/jobs", headers=H).json()
    assert jobs[0]["counts"]["1"]["wanted"] == 80 and jobs[0]["spend"]["cap_usd"] == 5.0
    assert mock_client.post("/ingest/jobs/job1/pause", headers=H).json()["status"] == "paused"
    assert mock_client.post("/ingest/jobs/job1/pause", headers=H).status_code == 409
    assert mock_client.post("/ingest/jobs/job1/resume", headers=H).json()["status"] == "running"
    assert mock_client.get("/ingest/jobs/job1", headers=H).json()["status"] == "running"
    assert mock_client.post("/ingest/jobs/nope/pause", headers=H).status_code == 404
    w = mock_client.get("/ingest/wanted", params={"limit": 50}, headers=H).json()
    assert w["total"] == 75 and len(w["items"]) == 50 and w["next_cursor"] == "50"
    rest = mock_client.get("/ingest/wanted", params={"limit": 50, "cursor": "50"}, headers=H).json()
    assert len(rest["items"]) == 25 and rest["next_cursor"] is None


def test_stats_sum_raw_bytes_from_the_client(mock_client):
    s = mock_client.get("/library/stats", headers=H).json()
    grid = next(c for c in s["corpora"] if c["corpus"] == "energy-grid")
    assert grid["with_raw"] == 1 and grid["raw_bytes"] == len(PDF) and grid["namespace"] == "energy-grid"
    assert s["vectors"] == 0 and s["chunks"] == 0  # empty fake namespaces


# --------------------------------------------------------------------------- interim client over Turbopuffer


def row(rid: str, seed: int, **kw) -> ItemRow:
    return ItemRow(id=rid, vector=unit(seed), **{"modality": "chunk", **kw})


async def seed_store(tmp_path: Path) -> tuple[Store, FakeTurbopuffer]:
    tp = FakeTurbopuffer()
    store = Store(tp, FakeEmbedder({"inverter oscillation": unit(7)}, default=3))
    await store.upsert(AddItemsRequest(corpus="energy-grid", source_key="nerc-large-loads", shelf="grid-dynamics",
                                       rows=[row(f"nerc-large-loads#{n}", n, title="NERC large loads", kind="seed",
                                                 text=f"large load ride-through part {n}", page=n + 1)
                                             for n in range(3)]))
    await store.upsert(AddItemsRequest(corpus="energy-grid", source_key="arxiv_2401.00001", rows=[
        row("arxiv_2401.00001#a", 8, modality="abstract", title="Inverter oscillations",
            text="We study inverter oscillation.",
            doi="10.48550/arxiv.2401.00001", license="cc-by", authors=["B. Grid", "C. Load"], requested_by="research",
            discovery_run="run1", file="energy-grid/arxiv_2401.00001.pdf", cited_by=9),
        row("arxiv_2401.00001#0", 7, title="Inverter oscillations", text="inverter oscillation damping", page=1,
            license="cc-by", requested_by="research", discovery_run="run1", file="energy-grid/arxiv_2401.00001.pdf"),
    ]))
    await store.upsert(AddItemsRequest(corpus="quantum", source_key="sneaky", rows=[
        row("sneaky#0", 1, title="Traversal", text="x", file="../../etc/passwd")]))
    raw = tmp_path / "raw" / "energy-grid"
    raw.mkdir(parents=True)
    (raw / "arxiv_2401.00001.pdf").write_bytes(PDF)
    return store, tp


async def test_interim_client_groups_rows_into_documents(tmp_path):
    store, _ = await seed_store(tmp_path)
    lib = StoreLibraryClient(store, raw_root=tmp_path / "raw")
    page = await lib.list_documents(DocumentQuery(corpus="energy-grid"))
    assert page.total == 2 and page.next_cursor is None
    by_id = {d.doc_id: d for d in page.items}
    seed, paper = by_id["nerc-large-loads"], by_id["arxiv_2401.00001"]
    assert (seed.kind, seed.rows, seed.raw, seed.modality) == ("seed", 3, None, "chunk")
    assert (paper.kind, paper.rows, paper.license, paper.authors) == ("discovered", 2, "cc-by", ["B. Grid", "C. Load"])
    assert paper.raw is not None and paper.raw.size == len(PDF) and paper.raw.content_type == "application/pdf"
    assert (await lib.list_documents(DocumentQuery(has_raw=True))).total == 1
    assert (await lib.list_documents(DocumentQuery(q="2401.00001"))).items[0].doc_id == "arxiv_2401.00001"
    everything = await lib.list_documents(DocumentQuery(limit=2))
    assert everything.total == 3 and everything.next_cursor == "2"
    sneaky = (await lib.list_documents(DocumentQuery(corpus="quantum"))).items[0]
    assert sneaky.raw is None and await lib.raw("sneaky", "quantum") is None


async def test_interim_client_scans_in_id_pages(tmp_path, monkeypatch):
    store, tp = await seed_store(tmp_path)
    monkeypatch.setattr(store_client, "SCAN_PAGE", 2)
    lib = StoreLibraryClient(store)
    assert (await lib.list_documents(DocumentQuery(corpus="energy-grid"))).total == 2
    scans = [q for q in tp.namespaces["energy-grid"].queries if q.get("exclude_attributes") == ["vector", "text"]]
    assert len(scans) == 3 and scans[1]["filters"][1] == "Gt" and "filters" not in scans[0]


async def test_interim_detail_orders_abstract_then_chunks_and_streams_raw(tmp_path):
    store, _ = await seed_store(tmp_path)
    lib = StoreLibraryClient(store, raw_root=tmp_path / "raw")
    d = await lib.get_document("arxiv_2401.00001", None)
    assert d is not None and d.corpus == "energy-grid" and d.abstract == "We study inverter oscillation."
    assert [c.id for c in d.chunks] == ["arxiv_2401.00001#a", "arxiv_2401.00001#0"] and d.chunks[0].vector is None
    assert d.cited_by == 9
    assert (await lib.get_document("arxiv_2401.00001", "energy-grid", include_vectors=True)).chunks[1].vector == unit(7)
    f = await lib.raw("arxiv_2401.00001", "energy-grid")
    assert f is not None and b"".join([c async for c in f.body]) == PDF
    assert await lib.get_document("missing", None) is None


async def test_interim_jobs_come_from_the_discovery_log(tmp_path):
    log = await DiscoveryLog(tmp_path / "discovery.sqlite").open()
    await log.start("run1", "energy-grid", "inverter oscillation", "research", None, False)
    await log.add_doc("run1", "energy-grid", "energy-grid", AddedDoc(
        source_key="arxiv_2401.00001", title="Inverter oscillations", year=2024, source="arxiv", url=None,
        license="cc-by", modality="chunk", rows=2), "research", datetime.now(UTC).isoformat())
    await log.add_openalex_cost("run1", 0.002)
    await log.finish("run1", "ok", DiscoverResult(run_id="run1", corpus="energy-grid", namespace="energy-grid",
                                                  query="q", requested_by="research", dry_run=False, added=[
        AddedDoc(source_key="k", title="t", year=None, source="arxiv", url=None, license=None, modality="chunk",
                 rows=2)]))
    store, _ = await seed_store(tmp_path)
    lib = StoreLibraryClient(store, discovery_log=log)
    [job] = await lib.jobs()
    assert (job.status, job.counts["0"].stored, job.spend.openalex_usd, job.spend.cap_usd) == ("done", 2, 0.002, 0.08)
    with pytest.raises(JobActionRefused):
        await lib.pause_job("run1")
    assert (await lib.wanted(None, None, 50, None)).total == 0
    await log.close()


async def test_default_app_serves_the_interim_backend_search_and_stats(tmp_path):
    store, _ = await seed_store(tmp_path)
    settings = Settings(api_token=SecretStr(TOKEN), state_dir=tmp_path)
    with TestClient(create_app(settings, store)) as c:
        docs = c.get("/library/documents", params={"corpus": "energy-grid"}, headers=H).json()
        assert docs["total"] == 2
        raw = c.get("/library/documents/arxiv_2401.00001/raw", headers=H)
        assert raw.status_code == 200 and raw.content == PDF
        s = c.get("/library/stats", headers=H).json()
        # the "sneaky" document sits in the hidden quantum namespace, which the Library totals leave out
        assert (s["documents"], s["vectors"], s["chunks"], s["raw_bytes"]) == (2, 5, 5, len(PDF))
        hits = c.get("/library/search", params={"q": "inverter oscillation", "corpus": "energy-grid"}, headers=H).json()
        assert hits["vector_leg"] and hits["hits"][0]["doc_id"] == "arxiv_2401.00001"
        assert len({h["doc_id"] for h in hits["hits"]}) == len(hits["hits"])  # one hit per document
        lexical = c.get("/library/search", params={"q": "ride-through", "mode": "text"}, headers=H).json()
        assert not lexical["vector_leg"] and lexical["hits"][0]["doc_id"] == "nerc-large-loads"
        assert c.get("/ingest/jobs", headers=H).json() == []
        assert c.get("/library/citations", params={"doc_id": "x"}, headers=H).json() == []


async def test_citations_come_from_epoch_records(tmp_path):
    settings, rt = await make_runtime(tmp_path)
    hit = Hit(id="ford1995#1", corpus="negative-energy", modality="chunk", score=0.5, title="Ford", citation="doi:x",
              locator="p. 4", quote="q")
    record = EpochRecord(epoch_id="ep-1", spec=EpochSpec(corpus="negative-energy", phenomenon="Casimir plates"),
                         prompt_version=1, git_rev="abc", started_at=datetime.now(UTC),
                         pack=EvidencePack(corpus="negative-energy", phenomenon="p", support=[hit], contradict=[],
                                           context=[], gaps=[]))
    rt.sink.records.mkdir(parents=True, exist_ok=True)
    (rt.sink.records / "ep-1.record.json").write_text(record.model_dump_json())
    with TestClient(create_app(settings, runtime=rt)) as c:
        cites = c.get("/library/citations", params={"doc_id": "ford1995"}, headers=DASH_H).json()
        got = [(x["epoch_id"], x["section"], x["hit_id"]) for x in cites]
        assert got == [("ep-1", "evidence: support", "ford1995#1")]
        assert c.get("/library/citations", params={"doc_id": "ford"}, headers=DASH_H).json() == []
        docs = c.get("/library/documents", params={"corpus": "negative-energy"}, headers=DASH_H).json()
        assert docs["items"][0]["doc_id"] == "ford1995"


# --------------------------------------------------------------------------- the page


def test_page_is_served_with_blob_previews_allowed_and_no_html_injection(mock_client):
    r = mock_client.get("/library")
    assert r.status_code == 200 and "<title>Library</title>" in r.text
    csp = r.headers["content-security-policy"]
    assert csp == LIBRARY_CSP and "frame-src 'self' blob:" in csp and "frame-ancestors 'none'" in csp
    assert "connect-src 'self'" in csp  # raw files come from this API, never a bucket URL
    source = PAGE.read_text()
    assert "innerHTML" not in source and "insertAdjacentHTML" not in source and "eval(" not in source
    assert "localStorage" not in source and "mode=url" not in source
    assert 'sandbox: ""' in source  # HTML snapshots render without scripts
    for path in ["/library/documents", "/ingest/jobs", "/ingest/wanted", "/library/stats", "/library/search",
                 "/library/citations", "/raw?"]:
        assert path in source, path
