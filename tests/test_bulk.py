import asyncio
import fcntl
import gzip
import io
import json
import shutil
import sqlite3
import subprocess
import sys
import textwrap
from datetime import date, datetime
from pathlib import Path

import httpx
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from fakes import FakeTurbopuffer, unit
from research.api import create_app
from research.bulk import cli, snapshot
from research.bulk.backfill import backfill_registry
from research.bulk.fetch import LegitFetcher, blocked, candidate_urls, citation_pdf_url
from research.bulk.jobs import JobStore, default_cap_period
from research.bulk.openalex import OpenAlexBudget, OpenAlexClient, PruneRule, authorship, keep, to_meta
from research.bulk.pipeline import BulkIngest, IngestConfig, PilotSpec, core_filter
from research.bulk.rawstore import LocalRawStore, S3RawStore, content_key
from research.bulk.registry import DocRegistry, normalize_doi
from research.bulk.snapshot import read_ids, row_to_meta
from research.bulk.sources import (
    ApiLimiter,
    Candidate,
    CrossrefDois,
    OstiSource,
    UnpaywallSource,
    open_access_landings,
)
from research.citations.db import CitationDB
from research.config import Settings
from research.models import AddItemsRequest, ItemRow
from research.store import Store


def tiny_pdf(text: str) -> bytes:
    """A minimal one-page PDF whose page text pypdf can extract."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref))
    return out.getvalue()


def work(
    wid: str,
    *,
    title: str,
    refs: list[str] = (),
    topic: str = "T10305",
    field: str = "Engineering",
    cited: int = 10,
    pdf: str | None = None,
    doi: str | None = None,
) -> dict:
    locs = (
        [
            {
                "pdf_url": pdf,
                "landing_page_url": f"https://pub.example/{wid}",
                "license": "cc-by",
                "version": "publishedVersion",
                "is_oa": True,
                "source": {"display_name": "Repo"},
            }
        ]
        if pdf
        else []
    )
    return {
        "id": f"https://openalex.org/{wid}",
        "doi": f"https://doi.org/{doi}" if doi else None,
        "title": title,
        "publication_year": 2020,
        "cited_by_count": cited,
        "referenced_works": [f"https://openalex.org/{r}" for r in refs],
        "primary_topic": {"id": f"https://openalex.org/{topic}", "field": {"display_name": field}},
        "open_access": {"oa_status": "green" if pdf else "closed"},
        "best_oa_location": locs[0] if locs else None,
        "locations": locs,
        "authorships": [],
        "abstract_inverted_index": {"Forced": [0], "oscillations": [1]},
        "ids": {},
        "primary_location": {
            "landing_page_url": f"https://pub.example/{wid}",
            "source": {"display_name": "IEEE TPWRS"},
        },
        "type": "article",
    }


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    async def embed_documents(self, texts):
        self.calls += 1
        return [unit(i % 700) for i, _ in enumerate(texts)]


# --------------------------------------------------------------------------- raw store


async def test_local_raw_store_is_content_addressed(tmp_path):
    store = LocalRawStore(tmp_path)
    a = await store.put(b"%PDF-1 same bytes", "application/pdf")
    b = await store.put(b"%PDF-1 same bytes", "application/pdf")
    assert a.key == b.key and a.key.startswith("raw/sha256/") and a.key.endswith(".pdf")
    assert await store.get(a.key) == b"%PDF-1 same bytes" and await store.exists(a.key)
    assert await store.signed_url(a.key) is None
    with pytest.raises(ValueError):
        await store.get("../escape")


class FakeS3:
    def __init__(self):
        self.objects = {}

    def put_object(self, **kw):
        assert kw["ACL"] == "private"
        self.objects[kw["Key"]] = kw

    def head_object(self, Bucket, Key):  # noqa: N803 - boto3's argument names
        from botocore.exceptions import ClientError  # noqa: PLC0415

        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")

    def get_object(self, Bucket, Key):  # noqa: N803
        return {"Body": io.BytesIO(self.objects[Key]["Body"])}

    def generate_presigned_url(self, op, Params, ExpiresIn):  # noqa: N803
        return f"https://bucket.example/{Params['Key']}?X-Amz-Expires={ExpiresIn}"


async def test_s3_raw_store_private_put_dedupe_and_presign():
    fake = FakeS3()
    store = S3RawStore(endpoint="https://x", region="nyc3", bucket="b", key_id="k", secret="s", client=fake)
    obj = await store.put(b"%PDF-1 bytes", "application/pdf")
    await store.put(b"%PDF-1 bytes", "application/pdf")
    assert len(fake.objects) == 1 and fake.objects[obj.key]["Metadata"]["sha256"] == obj.sha256
    signed = await store.signed_url(obj.key)
    assert "X-Amz-Expires=900" in signed.url and isinstance(signed.expires_at, datetime)
    assert await store.get(obj.key) == b"%PDF-1 bytes"


def test_content_key_extensions():
    assert content_key(b"x", "text/html")[0].endswith(".html")
    assert content_key(b"x", "application/vnd.apache.parquet", "vectors")[0].startswith("vectors/sha256/")


# --------------------------------------------------------------------------- registry


async def test_store_upsert_feeds_registry_and_paging(tmp_path):
    reg = DocRegistry(tmp_path / "lib.sqlite")
    store = Store(FakeTurbopuffer(), registry=reg)
    for i in range(5):
        await store.upsert(
            AddItemsRequest(
                corpus="energy-grid",
                source_key=f"doc{i}",
                rows=[
                    ItemRow(
                        id=f"doc{i}#a",
                        modality="abstract",
                        vector=unit(i),
                        title=f"Title {i}",
                        text="abs",
                        doi=f"10.1/X{i}",
                        kind="seed",
                    ),
                    ItemRow(
                        id=f"doc{i}#0",
                        modality="chunk",
                        vector=unit(i),
                        title=f"Title {i}",
                        text="body",
                        page=1,
                        kind="seed",
                    ),
                ],
            )
        )
    page = reg.list("energy-grid", limit=2)
    assert page.total == 5 and [d.doc_id for d in page.items] == ["doc0", "doc1"] and page.next_cursor
    page2 = reg.list("energy-grid", limit=2, cursor=page.next_cursor)
    assert [d.doc_id for d in page2.items] == ["doc2", "doc3"]
    d = reg.get("energy-grid", "doc1")
    assert d.rows == 2 and d.modality == "chunk" and d.doi == "10.1/x1" and d.abstract == "abs"
    assert reg.find_by_doi("energy-grid", "https://doi.org/10.1/X3") == "doc3"
    assert reg.list("energy-grid", q="Title 4").total == 1
    assert normalize_doi("DOI:10.1/AbC") == "10.1/abc"
    chunks = await store.chunks("energy-grid", "doc1")
    assert [c["id"] for c in chunks] == ["doc1#0", "doc1#a"] and "vector" not in chunks[0]


# --------------------------------------------------------------------------- pruning and fetch rules


def test_prune_rule():
    rule = PruneRule(core_topics=["T10305"])
    m = to_meta(work("W1", title="t"))
    assert keep(m, 0, rule) == (True, "core topic")
    off = to_meta(work("W2", title="t", topic="T99999"))
    assert keep(off, 1, rule)[0] is False and keep(off, 2, rule)[0] is True
    classic = to_meta(work("W3", title="t", topic="T99999", cited=500))
    assert keep(classic, 0, rule) == (True, "classic (highly cited)")
    bio = to_meta(work("W4", title="t", topic="T99999", field="Medicine"))
    assert keep(bio, 5, rule)[0] is False
    assert keep(to_meta(work("W5", title="")), 9, rule) == (False, "no title")


def test_shadow_libraries_are_never_candidates():
    meta = {
        "locations": [
            {"pdf_url": "https://sci-hub.se/10.1/x", "license": None},
            {"pdf_url": "https://libgen.rs/x.pdf"},
            {"pdf_url": "https://arxiv.org/pdf/1.pdf"},
        ],
        "landing_url": "https://www.nerc.com/report.pdf",
    }
    urls = [u for u, _ in candidate_urls(meta)]
    assert urls == ["https://arxiv.org/pdf/1.pdf", "https://www.nerc.com/report.pdf"]
    assert (
        blocked("https://annas-archive.org/md5/x")
        and blocked("https://z-lib.io/book")
        and not blocked("https://osti.gov/x")
    )


async def test_fetch_requires_a_real_pdf_and_refuses_blocked_redirects():
    pdf = tiny_pdf("hello")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private/")
        if request.url.path == "/ok.pdf":
            return httpx.Response(200, content=pdf, headers={"content-type": "application/pdf"})
        if request.url.path == "/landing":
            return httpx.Response(200, html="<html>paywall</html>")
        if request.url.path == "/redir":
            return httpx.Response(302, headers={"location": "https://sci-hub.se/x.pdf"})
        return httpx.Response(404)

    f = LegitFetcher(client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), per_host_interval_s=0)
    assert (await f.fetch_one("https://repo.example/ok.pdf", "cc-by")).data == pdf
    assert await f.fetch_one("https://repo.example/landing", None) is None
    assert await f.fetch_one("https://repo.example/private/x.pdf", None) is None  # robots
    assert await f.fetch_one("https://repo.example/redir", None) is None


# --------------------------------------------------------------------------- pipeline


def openalex_transport(works: dict[str, dict]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        flt = request.url.params.get("filter", "")
        if flt.startswith("openalex_id:"):
            ids = flt.split(":", 1)[1].split("|")
            return httpx.Response(
                200, json={"meta": {"next_cursor": None}, "results": [works[i] for i in ids if i in works]}
            )
        core = [w for w in works.values() if w["title"].startswith("Core")]
        first = request.url.params.get("cursor") == "*" or request.url.params.get("page") == "1"
        return httpx.Response(200, json={"meta": {"next_cursor": None}, "results": core if first else []})

    return httpx.MockTransport(handler)


def make_ingest(tmp_path: Path, works: dict, pdfs: dict[str, bytes], cap: float = 50.0):
    reg = DocRegistry(tmp_path / "lib.sqlite")
    tp = FakeTurbopuffer()
    store = Store(tp, registry=reg)

    def pub(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        data = pdfs.get(str(request.url))
        return (
            httpx.Response(200, content=data, headers={"content-type": "application/pdf"})
            if data
            else httpx.Response(404)
        )

    jobs = JobStore(tmp_path / "ingest.sqlite")
    cfg = IngestConfig.load()
    ingest = BulkIngest(
        jobs=jobs,
        store=store,
        registry=reg,
        raw=LocalRawStore(tmp_path / "raw"),
        embedder=FakeEmbedder(),
        openalex=OpenAlexClient(client=httpx.AsyncClient(transport=openalex_transport(works)), min_interval_s=0),
        fetcher=LegitFetcher(client=httpx.AsyncClient(transport=httpx.MockTransport(pub)), per_host_interval_s=0),
        config=cfg,
    )
    spec = PilotSpec(topics=["T10305"], phrases=["forced oscillation"], hops=1, max_core=100)
    job_id = jobs.create("pilot-test", "energy-grid", {"spec": spec.model_dump()}, cap)
    return ingest, job_id, tp, reg


async def test_pilot_core_plus_hop1_end_to_end(tmp_path):
    works = {
        "W1": work(
            "W1",
            title="Core forced oscillations A",
            refs=["W10", "W11", "W12"],
            pdf="https://repo.example/W1.pdf",
            doi="10.1/a",
        ),
        "W2": work("W2", title="Core forced oscillations B", refs=["W10", "W13"]),
        "W10": work("W10", title="Shared reference", topic="T99999", pdf="https://repo.example/W10.pdf"),  # 2 parents
        "W11": work("W11", title="In-topic reference"),
        "W12": work("W12", title="Off-topic medicine", topic="T99999", field="Medicine"),
        "W13": work("W13", title="Off-topic single parent", topic="T99999"),
    }
    pdfs = {
        "https://repo.example/W1.pdf": tiny_pdf("damping of forced oscillations " * 5),
        "https://repo.example/W10.pdf": tiny_pdf("swing equation " * 5),
    }
    ingest, job_id, tp, reg = make_ingest(tmp_path, works, pdfs)
    assert await ingest.run(job_id) == "done"

    s = ingest.jobs.summary(job_id)
    assert s.counts["0"].kept == 2 and s.counts["0"].stored == 1 and s.counts["0"].wanted == 1
    assert s.counts["1"].discovered == 4 and s.counts["1"].kept == 2 and s.counts["1"].pruned == 2
    assert s.spend.total_usd > 0 and s.spend.openalex_usd > 0

    w1 = reg.get("energy-grid", "openalex:W1")
    assert w1.status == "indexed" and w1.hop == 0 and w1.raw and w1.raw.content_type == "application/pdf"
    assert w1.license == "cc-by" and w1.source_url == "https://repo.example/W1.pdf"
    assert reg.get("energy-grid", "openalex:W2").status == "wanted"
    assert reg.get("energy-grid", "openalex:W10").cited_by_kept == 2
    wanted = reg.wanted("energy-grid")
    assert {w.doc_id for w in wanted.items} == {"openalex:W2", "openalex:W11"}
    rows = tp.namespace("energy-grid").rows
    assert "openalex:W1#a" in rows and "openalex:W1#0" in rows and rows["openalex:W1#0"]["file"] == w1.raw.key
    assert "openalex:W12#a" not in rows  # pruned papers are not stored

    snaps = list((tmp_path / "raw" / "vectors" / "energy-grid" / job_id).glob("*.parquet"))
    assert snaps
    table = pq.read_table(snaps[0])
    assert table.num_rows > 0 and table.schema.field("vector").type.list_size == 768

    # resumable: a second run does nothing new
    calls = ingest.embedder.calls
    assert await ingest.run(job_id) == "done" and ingest.embedder.calls == calls


async def test_cap_stops_the_job_before_passing_it(tmp_path):
    works = {"W1": work("W1", title="Core A", refs=[])}
    ingest, job_id, _, _ = make_ingest(tmp_path, works, {}, cap=0.0)
    assert await ingest.run(job_id) == "capped"
    assert "spent" in ingest.jobs.summary(job_id).last_error


async def test_pause_is_respected(tmp_path):
    works = {"W1": work("W1", title="Core A", refs=[])}
    ingest, job_id, _, _ = make_ingest(tmp_path, works, {})
    ingest.jobs.set(job_id, status="paused")
    ingest.jobs.set = ingest.jobs.set  # run() sets running first; pause again after core selection
    original = ingest.select_core

    async def select_then_pause(j, spec):
        n = await original(j, spec)
        ingest.jobs.set(j, status="paused")
        return n

    ingest.select_core = select_then_pause
    assert await ingest.run(job_id) == "paused"


def test_core_filter_quotes_phrases():
    f = core_filter(
        PilotSpec(topics=["T1", "T2"], phrases=["forced oscillation", "data center"], year_min=2010, cited_min=5)
    )
    assert "topics.id:T1|T2" in f and '"forced oscillation" OR "data center"' in f
    assert "publication_year:>2009" in f and "cited_by_count:>4" in f


# --------------------------------------------------------------------------- API


async def test_library_page_api_is_served_by_the_bulk_backend(tmp_path):
    works = {
        "W1": work("W1", title="Core A", refs=[], pdf="https://repo.example/W1.pdf"),
        "W2": work("W2", title="Core B paywalled", refs=[]),
    }
    ingest, job_id, tp, reg = make_ingest(tmp_path, works, {"https://repo.example/W1.pdf": tiny_pdf("grid " * 20)})
    await ingest.run(job_id)
    settings = Settings(api_token=SecretStr("tok-lib-test"), state_dir=tmp_path)
    app = create_app(settings, store=ingest.store)
    h = {"Authorization": "Bearer tok-lib-test"}
    with TestClient(app) as c:
        assert type(app.state.library).__name__ == "BulkLibraryClient"
        assert c.get("/library/documents").status_code == 401
        page = c.get("/library/documents", params={"corpus": "energy-grid"}, headers=h).json()
        assert page["total"] == 2 and page["next_cursor"] is None
        w1 = next(d for d in page["items"] if d["doc_id"] == "openalex:W1")
        assert w1["kind"] == "bulk" and w1["hop"] == 0 and w1["raw"]["content_type"] == "application/pdf"
        assert c.get("/library/documents", params={"has_raw": "false"}, headers=h).json()["total"] == 1
        doc = c.get("/library/documents/openalex%3AW1", params={"corpus": "energy-grid"}, headers=h).json()
        assert doc["abstract"] and doc["chunks"] and doc["chunks"][0]["vector"] is None
        assert doc["chunks"][0]["vector_dim"] == 768 and doc["openalex_id"] == "W1"
        withv = c.get("/library/documents/openalex%3AW1", params={"include_vectors": "true"}, headers=h).json()
        assert len(withv["chunks"][0]["vector"]) == 768
        raw = c.get("/library/documents/openalex%3AW1/raw", headers=h)
        assert raw.status_code == 200 and raw.content.startswith(b"%PDF-")
        assert raw.headers["content-type"] == "application/pdf"
        assert c.get("/library/documents/openalex%3AW1/raw", params={"mode": "url"}, headers=h).status_code == 400
        assert c.get("/library/documents/openalex%3AW2/raw", headers=h).status_code == 404
        jobs = c.get("/ingest/jobs", headers=h).json()
        assert jobs[0]["job_id"] == job_id and jobs[0]["status"] == "done" and jobs[0]["counts"]["0"]["stored"] == 1
        assert c.post(f"/ingest/jobs/{job_id}/pause", headers=h).status_code == 409  # finished jobs stay finished
        wanted = c.get("/ingest/wanted", headers=h).json()
        assert [w["doc_id"] for w in wanted["items"]] == ["openalex:W2"]


async def test_backfill_registers_existing_rows_in_every_corpus(tmp_path):
    tp = FakeTurbopuffer()
    plain = Store(tp)  # written before the registry existed
    await plain.upsert(
        AddItemsRequest(
            corpus="energy-grid",
            source_key="nerc",
            rows=[
                ItemRow(id=f"nerc#{i}", modality="chunk", vector=unit(i), title="NERC", text="t", kind="seed")
                for i in range(3)
            ],
        )
    )
    await plain.upsert(
        AddItemsRequest(
            corpus="negative-energy",
            source_key="arxiv:1",
            rows=[
                ItemRow(id="arxiv:1#a", modality="abstract", vector=unit(1), title="QI", text="abs", kind="discovered")
            ],
        )
    )
    reg = DocRegistry(tmp_path / "lib.sqlite")
    assert reg.is_empty()
    counts = await backfill_registry(Store(tp, registry=reg), reg)
    assert counts["energy-grid"] == 1 and counts["negative-energy"] == 1 and counts["quantum"] == 0
    assert reg.get("energy-grid", "nerc").rows == 3 and reg.get("energy-grid", "nerc").kind == "seed"
    assert reg.get(None, "arxiv:1").corpus == "negative-energy"
    all_page = reg.list(None, limit=1)
    assert all_page.total == 2 and all_page.next_cursor
    second = reg.list(None, limit=1, cursor=all_page.next_cursor)
    assert {all_page.items[0].corpus, second.items[0].corpus} == {"energy-grid", "negative-energy"}
    assert reg.list("energy-grid").total == 1


async def test_openalex_pages_without_a_key_and_uses_cursors_with_one():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        page = int(request.url.params.get("page", "1"))
        n = 200 if page == 1 else 5
        return httpx.Response(
            200, json={"meta": {"next_cursor": None}, "results": [work(f"W{page}{i}", title="t") for i in range(n)]}
        )

    keyless = OpenAlexClient(client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), min_interval_s=0)
    out = await keyless.search("x", max_results=1000)
    assert len(out) == 205 and [s.get("page") for s in seen] == ["1", "2"] and "cursor" not in seen[0]
    seen.clear()
    keyed = OpenAlexClient(
        api_key="k-test", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), min_interval_s=0
    )
    await keyed.search("x", max_results=10)
    assert seen[0]["cursor"] == "*" and seen[0]["api_key"] == "k-test"


async def test_all_namespaces_listing_in_the_library_api(tmp_path):
    reg = DocRegistry(tmp_path / "library.sqlite")
    store = Store(FakeTurbopuffer(), registry=reg)
    for corpus, key in (("energy-grid", "a"), ("quantum", "b")):
        await store.upsert(
            AddItemsRequest(
                corpus=corpus,
                source_key=key,
                rows=[ItemRow(id=f"{key}#a", modality="abstract", vector=unit(1), title=key, text="t", kind="seed")],
            )
        )
    app = create_app(Settings(api_token=SecretStr("tok-all"), state_dir=tmp_path), store=store)
    with TestClient(app) as c:
        h = {"Authorization": "Bearer tok-all"}
        page = c.get("/library/documents", headers=h).json()
        assert {d["corpus"] for d in page["items"]} == {"energy-grid", "quantum"}
        assert c.get("/library/documents/b", headers=h).json()["corpus"] == "quantum"


async def test_openalex_burst_429_is_retried_and_cost_comes_from_the_header(monkeypatch):
    calls = {"n": 0}

    async def no_sleep(_):
        return None

    monkeypatch.setattr("research.bulk.openalex.asyncio.sleep", no_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"x-ratelimit-remaining-usd": "0.07", "retry-after": "1"})
        return httpx.Response(
            200, headers={"x-ratelimit-cost-usd": "0.001"}, json={"meta": {}, "results": [work("W1", title="t")]}
        )

    oa = OpenAlexClient(client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), min_interval_s=0)
    out = await oa.search("x", max_results=5)
    assert len(out) == 1 and calls["n"] == 2 and oa.spent_usd == pytest.approx(0.001)


async def test_openalex_per_second_429_without_budget_header_is_retried(monkeypatch):
    calls = {"n": 0}

    async def no_sleep(_):
        return None

    monkeypatch.setattr("research.bulk.openalex.asyncio.sleep", no_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(429, headers={"retry-after": "1"}, json={"reason": "broad_boolean_query"})
        return httpx.Response(200, json={"meta": {}, "results": [work("W1", title="t")]})

    oa = OpenAlexClient(client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), min_interval_s=0)
    assert len(await oa.search("x", max_results=5)) == 1 and calls["n"] == 3


async def test_openalex_429_with_no_budget_left_raises_budget():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"x-ratelimit-remaining-usd": "0", "x-ratelimit-reset": "100"})

    oa = OpenAlexClient(client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), min_interval_s=0)
    with pytest.raises(OpenAlexBudget):
        await oa.search("x", max_results=5)


def test_snapshot_row_to_meta_matches_the_api_shape():
    row = {
        "id": "https://openalex.org/W9",
        "doi": "https://doi.org/10.1/z",
        "title": "Forced oscillations",
        "publication_year": 2021,
        "cited_by_count": 12,
        "referenced_works": ["https://openalex.org/W1", "https://openalex.org/W2"],
        "primary_topic": {"id": "https://openalex.org/T10305", "field": {"display_name": "Engineering"}},
        "open_access": {"oa_status": "green"},
        "best_oa_location": {"license": "cc-by"},
        "locations": [
            {
                "pdf_url": "https://arxiv.org/pdf/1.pdf",
                "landing_page_url": "https://arxiv.org/abs/1",
                "license": "cc-by",
                "version": "acceptedVersion",
                "is_oa": True,
                "source": {"display_name": "arXiv"},
            }
        ],
        "authorships": [{"author": {"display_name": "A. Author"}}],
        "abstract_inverted_index": '{"Forced": [0], "oscillations": [1], "grow": [2]}',
        "ids": [("openalex", "W9"), ("pmcid", "PMC1")],
        "primary_location": {"landing_page_url": "https://doi.org/10.1/z", "source": {"display_name": "TPWRS"}},
        "type": "article",
    }
    m = row_to_meta(row)
    api = to_meta(
        {**row, "ids": {"pmcid": "PMC1"}, "abstract_inverted_index": json.loads(row["abstract_inverted_index"])}
    )
    assert m == api
    assert m["refs"] == ["W1", "W2"] and m["abstract"] == "Forced oscillations grow" and m["pmcid"] == "PMC1"


async def test_snapshot_source_waits_for_import_then_continues_with_abstract_tier(tmp_path):
    works = {
        "W1": work("W1", title="Core forced oscillations A", refs=["W10", "W12"]),
        "W10": work("W10", title="In-topic ref", pdf="https://repo.example/W10.pdf"),
        "W12": work("W12", title="Off-topic ref", topic="T99999"),
    }
    ingest, job_id, tp, reg = make_ingest(tmp_path, works, {"https://repo.example/W10.pdf": tiny_pdf("swing " * 9)})
    ingest.snapshot_dir = tmp_path / "snapshots"
    spec = PilotSpec(
        topics=["T10305"],
        phrases=["forced oscillation"],
        hops=1,
        max_core=100,
        metadata_source="snapshot",
        abstract_tier_hops=[1],
    )
    ingest.jobs.set(job_id, params=json.dumps({"spec": spec.model_dump()}))

    assert await ingest.run(job_id) == "paused"
    s = ingest.jobs.summary(job_id)
    assert "waiting for the snapshot import of hop 1" in s.last_error
    ids_file = tmp_path / "snapshots" / job_id / "hop1-ids.txt.gz"
    assert read_ids(ids_file) == {"W10", "W12"}

    snap = tmp_path / "snapshots" / job_id / "hop1.jsonl.gz"
    with gzip.open(snap, "wt") as f:
        for wid in ("W10", "W12"):
            f.write(json.dumps(to_meta(works[wid])) + "\n")
    ingest.jobs.set(job_id, status="queued")
    assert await ingest.run(job_id) == "done"
    s = ingest.jobs.summary(job_id)
    assert s.counts["1"].stored == 1 and s.counts["1"].abstract == 1
    off = reg.get("energy-grid", "openalex:W12")
    assert off.status == "indexed" and off.modality == "abstract" and off.hop == 1 and off.raw is None
    assert "openalex:W12#a" in tp.namespace("energy-grid").rows


async def test_worker_lock_allows_one_worker(tmp_path):
    lock = (tmp_path / "ingest-worker.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # a second worker sees the lock and returns without building anything
    await cli.worker(Settings(state_dir=tmp_path), IngestConfig.load())


async def test_core_is_ingested_while_waiting_for_the_hop1_snapshot(tmp_path):
    works = {"W1": work("W1", title="Core A", refs=["W10"], pdf="https://repo.example/W1.pdf")}
    ingest, job_id, tp, reg = make_ingest(tmp_path, works, {"https://repo.example/W1.pdf": tiny_pdf("grid " * 9)})
    ingest.snapshot_dir = tmp_path / "snapshots"
    spec = PilotSpec(topics=["T10305"], phrases=["x"], hops=1, metadata_source="snapshot")
    ingest.jobs.set(job_id, params=json.dumps({"spec": spec.model_dump()}))
    assert await ingest.run(job_id) == "paused"
    assert reg.get("energy-grid", "openalex:W1").status == "indexed"  # core stored before the wait
    assert (tmp_path / "snapshots" / job_id / "hop1-ids.txt.gz").exists()


ISOLATED = textwrap.dedent("""
    import importlib.abc, json, runpy, sys

    class NoResearch(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "research" or name.startswith("research."):
                raise ImportError(f"snapshot.py must not import {name}")
            return None

    sys.meta_path.insert(0, NoResearch())
    mod = runpy.run_path("snapshot.py")
    meta = mod["row_to_meta"]({"id": "https://openalex.org/W9", "title": "t",
                               "authorships": [{"author": {"id": "https://openalex.org/A1", "display_name": "A"},
                                                "institutions": [{"id": "https://openalex.org/I1"}]}]})
    print(json.dumps(meta["authorships"]))
    sys.argv = ["snapshot.py", "--help"]
    try:
        runpy.run_path("snapshot.py", run_name="__main__")
    except SystemExit as exc:
        assert exc.code in (0, None), exc.code
""")


def test_snapshot_runs_as_a_single_file(tmp_path):
    """The extractor is copied alone to the snapshot droplet: no imports from the research package."""
    shutil.copy(Path(snapshot.__file__), tmp_path / "snapshot.py")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    proc = subprocess.run([sys.executable, "-c", ISOLATED], cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr[-2000:]
    first = proc.stdout.splitlines()[0]
    assert json.loads(first)[0]["institutions"][0]["id"] == "https://openalex.org/I1"


def test_snapshot_authorship_copy_matches_the_api_helper():
    rows = [None, {}, {"author": {"id": "A1", "display_name": "X", "orcid": "O"},
                       "institutions": [None, {"id": "I1", "display_name": "Lab", "ror": "R", "country_code": "US"}]}]
    assert [snapshot.authorship(a) for a in rows] == [authorship(a) for a in rows]


# --------------------------------------------------------------------------- extra full-text sources


def landing_html(pdf_path: str) -> str:
    return f'<html><head><meta name="citation_pdf_url" content="{pdf_path}"></head><body>record</body></html>'


async def test_oa_landing_page_is_followed_through_citation_pdf_url():
    pdf = tiny_pdf("inertia " * 5)

    def handler(request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        if path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /\n" if host == "closed.example" else "")
        if host == "hdl.example":
            return httpx.Response(302, headers={"location": "https://repo.example/items/7"})
        if (host, path) == ("repo.example", "/items/7"):
            return httpx.Response(200, html=landing_html("/bitstreams/7/download"))
        if (host, path) == ("repo.example", "/bitstreams/7/download"):
            return httpx.Response(200, content=pdf, headers={"content-type": "application/octet-stream"})
        if host == "hdl2.example":
            return httpx.Response(302, headers={"location": "https://closed.example/items/8"})
        return httpx.Response(404)

    f = LegitFetcher(client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), per_host_interval_s=0)
    meta = {"locations": [{"pdf_url": None, "landing_page_url": "https://hdl.example/1", "license": "cc-by"},
                          {"pdf_url": None, "landing_page_url": "https://ieeexplore.ieee.org/document/1"}],
            "landing_url": "https://doi.org/10.1/x"}
    got = await f.fetch(meta)
    assert got.data == pdf and got.source == "openalex-landing" and got.license == "cc-by"
    assert got.url == "https://repo.example/bitstreams/7/download"
    # robots.txt of the host a redirect lands on is honoured too
    assert await f.fetch({"locations": [{"pdf_url": None, "landing_page_url": "https://hdl2.example/2"}]}) is None
    assert citation_pdf_url(landing_html("a.pdf"), "https://r.example/x/") == "https://r.example/x/a.pdf"
    swapped = '<meta content="/b.pdf" name="citation_pdf_url">'
    assert citation_pdf_url(swapped, "https://r.example/x/") == "https://r.example/b.pdf"


def test_landings_skip_publishers_that_never_serve_bots_a_pdf():
    meta = {"locations": [{"pdf_url": None, "landing_page_url": "https://www.sciencedirect.com/science/article/1"},
                          {"pdf_url": "https://repo.example/a.pdf", "landing_page_url": "https://repo.example/a"},
                          {"pdf_url": None, "landing_page_url": "https://dspace.example/handle/1"}],
            "landing_url": "https://pure.example/en/publications/x"}
    assert [c.url for c in open_access_landings(meta)] == ["https://dspace.example/handle/1",
                                                           "https://pure.example/en/publications/x"]
    assert open_access_landings({"locations": [], "landing_url": "https://doi.org/10.1/x"}) == []


def sources_transport(pdf: bytes, calls: list[str]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.url.host}{request.url.path}")
        host, path = request.url.host, request.url.path
        if path == "/robots.txt":
            return httpx.Response(404)
        if host == "api.crossref.org":
            assert request.url.params["mailto"] == "me@example.org"
            return httpx.Response(200, json={"message": {"items": [
                {"DOI": "10.9/OTHER", "title": ["Something else entirely"], "issued": {"date-parts": [[2015]]}},
                {"DOI": "10.9/ABC", "title": ["Inertia Estimation in Low-Inertia Grids"],
                 "issued": {"date-parts": [[2016]]}},
            ]}})
        if host == "api.unpaywall.org":
            assert path == "/v2/10.9/abc" and request.url.params["email"] == "me@example.org"
            return httpx.Response(200, json={"oa_locations": [
                {"url_for_pdf": "https://ieeexplore.ieee.org/ielx7/1.pdf", "host_type": "publisher"},
                {"url_for_pdf": "https://broken.example/x.pdf", "host_type": "repository", "license": "cc-by"},
                {"url_for_pdf": None, "url_for_landing_page": "https://eprints.example/12", "host_type": "repository",
                 "license": "cc-by-nc"},
            ]})
        if host == "eprints.example" and path == "/12":
            return httpx.Response(200, html=landing_html("https://eprints.example/12/1/paper.pdf"))
        if host == "eprints.example" and path == "/12/1/paper.pdf":
            return httpx.Response(200, content=pdf, headers={"content-type": "application/pdf"})
        if host == "www.osti.gov" and path == "/api/v1/records":
            return httpx.Response(200, json=[
                {"title": "Unrelated report on turbines", "links": [{"rel": "fulltext", "href": "https://x/1"}]},
                {"title": "Inertia estimation in low-inertia grids.",
                 "links": [{"rel": "citation", "href": "https://www.osti.gov/biblio/5"},
                           {"rel": "fulltext", "href": "https://www.osti.gov/servlets/purl/5"}]},
            ])
        if host == "www.osti.gov" and path == "/servlets/purl/5":
            return httpx.Response(200, content=pdf, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


async def test_unpaywall_every_location_with_a_crossref_doi_for_a_paper_without_one():
    pdf, calls = tiny_pdf("estimation " * 5), []
    http = httpx.AsyncClient(transport=sources_transport(pdf, calls))
    limiter = ApiLimiter({"unpaywall": 0, "crossref": 0, "osti": 0})
    unpaywall = UnpaywallSource(http, limiter, "me@example.org", CrossrefDois(http, limiter, "me@example.org"))
    f = LegitFetcher(client=http, per_host_interval_s=0, sources=[unpaywall])
    got = await f.fetch({"title": "Inertia estimation in low-inertia grids", "year": 2016, "doi": None,
                         "locations": [], "landing_url": None})
    assert got.data == pdf and got.source == "unpaywall:repository" and got.license == "cc-by-nc"
    assert got.doi == "10.9/abc" and got.url == "https://eprints.example/12/1/paper.pdf"
    assert not any("ieeexplore" in c for c in calls)  # robots.txt disallows its PDFs for every crawler
    # a wrong year rejects the Crossref match, so Unpaywall is not asked
    calls.clear()
    assert await unpaywall.candidates({"title": "Inertia estimation in low-inertia grids", "year": 2010}) == []
    assert not any("unpaywall" in c for c in calls)


async def test_osti_matches_the_exact_title_only():
    pdf, calls = tiny_pdf("report " * 5), []
    http = httpx.AsyncClient(transport=sources_transport(pdf, calls))
    osti = OstiSource(http, ApiLimiter({"osti": 0}))
    found = await osti.candidates({"title": "Inertia Estimation in Low-Inertia Grids"})
    assert [(c.url, c.source) for c in found] == [("https://www.osti.gov/servlets/purl/5", "osti")]
    assert await osti.candidates({"title": "short"}) == []


async def test_a_failing_source_does_not_stop_the_fetch():
    class Broken:
        name = "broken"

        async def candidates(self, meta):
            raise ValueError("bad payload")

    class Good:
        name = "good"

        async def candidates(self, meta):
            return [Candidate("https://repo.example/ok.pdf", "cc-by", "good")]

    pdf = tiny_pdf("ok " * 5)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ok.pdf":
            return httpx.Response(200, content=pdf)
        return httpx.Response(404)

    f = LegitFetcher(client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), per_host_interval_s=0,
                     sources=[Broken(), Good()])
    assert (await f.fetch({"locations": []})).source == "good"


def test_fetch_sources_follow_the_config():
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    cfg = IngestConfig.load().fetch
    names = [s.name for s in cli.fetch_sources(cfg, http, "me@example.org")]
    assert names == list(cfg.sources) and cfg.follow_landings
    assert cli.fetch_sources(cfg.model_copy(update={"sources": []}), http, "x") == []


async def test_wanted_papers_from_an_older_fetcher_are_retried_with_provenance(tmp_path):
    works = {"W1": work("W1", title="Core inertia estimation", refs=[], doi="10.1/w1"),
             "W2": work("W2", title="Core damping control", refs=[], doi="10.1/w2")}
    ingest, job_id, _, reg = make_ingest(tmp_path, works, {})
    spec = PilotSpec(topics=["T10305"], phrases=["x"], hops=0, max_core=100)
    ingest.jobs.set(job_id, params=json.dumps({"spec": spec.model_dump()}))
    assert await ingest.run(job_id) == "done"
    assert ingest.jobs.summary(job_id).counts["0"].wanted == 2
    calls = ingest.embedder.calls
    assert await ingest.run(job_id) == "done" and ingest.embedder.calls == calls  # same revision: no retry

    # W1 was marked wanted by an older fetcher; a new source now finds it
    ingest.jobs.mark(job_id, "W1", "wanted", error=None)
    pdf = tiny_pdf("inertia estimation " * 5)

    class Found:
        name = "unpaywall"

        async def candidates(self, meta):
            return [Candidate("https://repo2.example/w1.pdf", "cc-by-nc", "unpaywall:repository")]

    def pub(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/w1.pdf":
            return httpx.Response(200, content=pdf, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    ingest.fetcher = LegitFetcher(client=httpx.AsyncClient(transport=httpx.MockTransport(pub)),
                                  per_host_interval_s=0, sources=[Found()])
    ingest.jobs.set(job_id, status="queued")
    assert await ingest.run(job_id) == "done"
    s = ingest.jobs.summary(job_id)
    assert s.counts["0"].stored == 1 and s.counts["0"].wanted == 1
    w1 = reg.get("energy-grid", "openalex:W1")
    assert w1.status == "indexed" and w1.fulltext_source == "unpaywall:repository"
    assert w1.source_url == "https://repo2.example/w1.pdf" and w1.license == "cc-by-nc" and w1.raw
    meta = ingest.jobs.papers(job_id, states=("stored",))[0]["meta"]
    assert meta["fulltext"]["source"] == "unpaywall:repository" and meta["fulltext"]["fetch_revision"] >= 2
    assert reg.get("energy-grid", "openalex:W2").status == "wanted"  # W2 had the current revision's note


def test_registry_adds_the_fulltext_source_column_to_an_old_database(tmp_path):
    path = tmp_path / "old.sqlite"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE documents (corpus TEXT NOT NULL, doc_id TEXT NOT NULL, title TEXT, year INTEGER, "
               "doi TEXT, url TEXT, authors TEXT, venue TEXT, kind TEXT, hop INTEGER, status TEXT NOT NULL DEFAULT "
               "'indexed', modality TEXT, rows INTEGER DEFAULT 0, license TEXT, oa_status TEXT, abstract TEXT, "
               "openalex_id TEXT, cited_by INTEGER, source_url TEXT, raw_key TEXT, raw_sha256 TEXT, raw_size INTEGER, "
               "raw_content_type TEXT, cited_by_kept INTEGER DEFAULT 0, ingested_at TEXT, "
               "PRIMARY KEY (corpus, doc_id))")
    db.execute("INSERT INTO documents (corpus, doc_id, title) VALUES ('c', 'd', 't')")
    db.commit()
    db.close()
    reg = DocRegistry(path)
    reg.upsert("c", "d", fulltext_source="osti")
    assert reg.get("c", "d").fulltext_source == "osti"


def test_kept_papers_come_lower_hop_first(tmp_path):
    jobs = JobStore(tmp_path / "ingest.sqlite")
    job = jobs.create("j", "energy-grid", {}, 10.0)
    jobs.add_papers(job, 1, [("W1", {}, 2), ("W2", {}, 2)])
    jobs.add_papers(job, 0, [("W9", {}, 0)])
    for oid in ("W1", "W2", "W9"):
        jobs.mark(job, oid, "kept")
    assert [p["openalex_id"] for p in jobs.papers(job, states=("kept",), limit=2)] == ["W9", "W1"]


async def test_bulk_worker_records_what_it_writes_in_the_citation_manifest(tmp_path, monkeypatch):
    """Cited crawl papers were all 'not_in_manifest' (blocking) because only the API's store recorded sources."""
    reg = DocRegistry(tmp_path / "library.sqlite")
    store = Store(FakeTurbopuffer(), registry=reg)
    monkeypatch.setattr(cli, "build_store", lambda settings: store)
    settings = Settings(state_dir=tmp_path, embedder_bulk_url="https://embed.example")
    ingest, http = await cli.build(settings, IngestConfig.load())
    try:
        await ingest.store.upsert(AddItemsRequest(corpus="energy-grid", source_key="openalex:W1", rows=[
            ItemRow(id="openalex:W1#a", modality="abstract", vector=unit(1), title="T", text="abs", kind="seed")]))
    finally:
        await http.aclose()
    db = await CitationDB(tmp_path / "citations.sqlite").open()
    try:
        assert await db.in_manifest("energy-grid", "openalex:W1")
    finally:
        await db.close()


async def test_worker_runs_runnable_jobs_concurrently(tmp_path, monkeypatch):
    jobs = JobStore(tmp_path / "ingest.sqlite")
    a = jobs.create("grid", "energy-grid", {}, 10.0)
    b = jobs.create("wm", "energy-grid", {}, 10.0)
    both_started = asyncio.Event()
    started: list[str] = []

    class Ingest:
        def __init__(self) -> None:
            self.jobs = jobs
            self.snapshot_dir = None

        async def run(self, job_id: str) -> str:
            started.append(job_id)
            if len(started) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=2)  # times out if the jobs ran one after another
            jobs.set(job_id, status="done")
            return "done"

    async def fake_build(settings, config):
        return Ingest(), httpx.AsyncClient()

    monkeypatch.setattr(cli, "build", fake_build)
    await cli.worker(Settings(state_dir=tmp_path), IngestConfig.load(), once=True)
    assert sorted(started) == sorted([a, b])
    assert {j.status for j in jobs.list_jobs()} == {"done"}


class Clock:
    def __init__(self, day: date) -> None:
        self.day = day

    def __call__(self) -> date:
        return self.day


def test_daily_cap_counts_spend_per_et_day_and_keeps_the_total(tmp_path):
    clock = Clock(date(2026, 12, 11))
    jobs = JobStore(tmp_path / "ingest.sqlite", default_period="day", today=clock)
    job = jobs.create("j", "energy-grid", {}, 150.0)
    jobs.add_spend(job, modal=100.0, turbopuffer=20.0)
    sp = jobs.summary(job).spend
    assert (sp.cap_period, sp.today_usd, sp.total_usd, sp.day) == ("day", 120.0, 120.0, "2026-12-11")
    clock.day = date(2026, 12, 12)
    jobs.add_spend(job, modal=5.0)
    sp = jobs.summary(job).spend
    assert (sp.today_usd, sp.total_usd) == (5.0, 125.0)
    jobs.set(job, cap_period="total")  # a job's own period overrides the config default
    assert jobs.summary(job).spend.cap_period == "total"


def test_old_job_tables_gain_the_cap_period_column(tmp_path):
    path = tmp_path / "ingest.sqlite"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, name TEXT, corpus TEXT, status TEXT, phase TEXT, "
               "params TEXT, started_at TEXT, updated_at TEXT, last_error TEXT, modal_usd REAL DEFAULT 0, "
               "turbopuffer_usd REAL DEFAULT 0, openalex_usd REAL DEFAULT 0, cap_usd REAL)")
    db.execute("INSERT INTO jobs (job_id, name, corpus, status, phase, params, cap_usd) "
               "VALUES ('j1', 'old', 'energy-grid', 'running', 'fetch', '{}', 20)")
    db.commit()
    db.close()
    jobs = JobStore(path, default_period="day")
    assert jobs.summary("j1").spend.cap_period == "day"


def test_the_crawl_config_caps_each_job_per_day():
    cfg = IngestConfig.load()
    assert cfg.caps.job_period == "day" and default_cap_period() == "day"
    assert cfg.caps.job_usd_default == 150.0


async def test_a_day_capped_job_waits_for_midnight_et_then_continues(tmp_path):
    works = {"W1": work("W1", title="Core A", refs=[], pdf="https://repo.example/W1.pdf")}
    ingest, job_id, tp, reg = make_ingest(tmp_path, works, {"https://repo.example/W1.pdf": tiny_pdf("grid " * 9)},
                                          cap=1.0)
    clock = Clock(date(2026, 12, 11))
    ingest.jobs.today = clock
    ingest.jobs.set(job_id, cap_period="day")
    ingest.jobs.add_spend(job_id, modal=1.0)  # today's budget is spent
    ingest.day_poll_s = 0
    polls = {"n": 0}
    real_sleep = asyncio.sleep

    async def tick(_):
        polls["n"] += 1
        if polls["n"] == 3:
            clock.day = date(2026, 12, 12)  # midnight ET passes while the job waits
        await real_sleep(0)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("research.bulk.pipeline.asyncio.sleep", tick)
        status = await ingest.run(job_id)
    assert status == "running" and polls["n"] == 3
    s = ingest.jobs.summary(job_id)
    assert s.counts["0"].kept == 1 and s.counts["0"].stored == 0  # no fetch or embed past the day's cap
    assert s.last_error is None and s.spend.today_usd < 0.01  # the new day starts empty; the next run continues
    assert await ingest.run(job_id) == "done"
    assert ingest.jobs.summary(job_id).counts["0"].stored == 1


async def test_a_paused_job_stops_waiting_for_the_next_day(tmp_path):
    ingest, job_id, _, _ = make_ingest(tmp_path, {}, {}, cap=1.0)
    ingest.jobs.set(job_id, cap_period="day")
    ingest.jobs.add_spend(job_id, modal=2.0)
    ingest.day_poll_s = 0
    real_sleep = asyncio.sleep

    async def pause(_):
        ingest.jobs.set(job_id, status="paused")
        await real_sleep(0)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("research.bulk.pipeline.asyncio.sleep", pause)
        assert await ingest.run(job_id) == "paused"


async def test_window_writes_run_concurrently_within_the_limit(tmp_path):
    ingest, _, _, _ = make_ingest(tmp_path, {}, {})
    ingest.config.batching.write_concurrency = 3
    live = {"now": 0, "max": 0}

    async def write(_):
        live["now"] += 1
        live["max"] = max(live["max"], live["now"])
        await asyncio.sleep(0.01)
        live["now"] -= 1

    await ingest._gather_writes(list(range(10)), write)
    assert live["max"] == 3
