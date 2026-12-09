"""Discovery: recorded source responses replayed through httpx.MockTransport. No test opens a socket."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from agentfakes import ScriptedProvider, caps, ledger, prices, routing
from fakes import FakeEmbedder, FakeTurbopuffer, unit
from research.api import create_app
from research.config import Settings
from research.discovery import DiscoverRequest, DiscoveryConfig, DiscoveryRefused, build_discovery, cli
from research.discovery.admission import admit
from research.discovery.fulltext import chunk_pages, fetch_pdf, is_safe_url
from research.discovery.models import Candidate, content_hash, normalize_arxiv, normalize_doi
from research.discovery.service import merge
from research.discovery.sources import (
    Http,
    RateLimiter,
    SourceError,
    parse_arxiv,
    parse_core,
    parse_openalex,
    parse_semantic_scholar,
    parse_unpaywall,
)
from research.discovery.tool import TOOL_NAME, run_tool, tool_spec
from research.embedder import DOCUMENT_BATCH, HttpEmbedder
from research.models import VECTOR_DIM, AddItemsRequest, ItemRow
from research.runtime import build_runtime
from research.store import Store

FIX = Path(__file__).parent / "fixtures" / "discovery"
CONFIG = DiscoveryConfig.load()
PHYSLETB_PDF = "https://www.sciencedirect.com/science/article/pii/S0370269303010475/pdf"


def fixture(name: str) -> str:
    return (FIX / name).read_text()


def make_pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF, one text line per page, so pypdf has something real to extract."""
    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        stream = f"BT /F1 8 Tf 20 700 Td ({text}) Tj ET".encode()
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
                    f"/Contents {5 + 2 * i} 0 R >>".encode())
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


PAGE_WORDS = [" ".join(f"p{p}w{i}" for i in range(250)) for p in (1, 2)]


class Router:
    """Answers each source host from its fixture and records every request."""

    def __init__(self, *, s2_ok: bool = False, pdf: bytes | None = None) -> None:
        self.s2_ok = s2_ok
        self.pdf = pdf if pdf is not None else make_pdf(PAGE_WORDS)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host, path = request.url.host, request.url.path
        if host == "export.arxiv.org":
            return httpx.Response(200, text=fixture("arxiv_quantum_inequalities.xml"))
        if host == "api.openalex.org":
            return httpx.Response(200, text=fixture("openalex_quantum_inequalities.json"))
        if host == "api.semanticscholar.org":
            if self.s2_ok:
                return httpx.Response(200, text=fixture("s2_synthetic_search.json"))
            return httpx.Response(429, text=fixture("s2_429.json"))
        if host == "api.core.ac.uk":
            return httpx.Response(200, text=fixture("core_quantum_inequalities.json"))
        if host == "api.unpaywall.org":
            if path.endswith("10.1016/j.physletb.2003.07.026"):
                return httpx.Response(200, text=fixture("unpaywall_physletb_2003_07_026.json"))
            return httpx.Response(404, json={"error": True})
        if str(request.url) == PHYSLETB_PDF or host == "fixture.example.org":
            return httpx.Response(200, content=self.pdf, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    def hosts(self) -> list[str]:
        return [r.url.host for r in self.requests]


def fast_config(**limits: object) -> DiscoveryConfig:
    cfg = CONFIG.model_copy(deep=True)
    cfg.rate = dict.fromkeys(cfg.rate, 0.0)
    cfg.limits = cfg.limits.model_copy(update=limits)
    return cfg


async def make_service(tmp_path, *, router=None, store=None, spend=None, embedder=None, config=None, no_embedder=False):
    router = router or Router()
    store = store or Store(FakeTurbopuffer(), FakeEmbedder())
    settings = Settings(state_dir=tmp_path, discovery_contact_email="fixtures@example.org")
    svc = await build_discovery(settings, store, ledger=spend,
                                embedder=None if no_embedder else (embedder or FakeEmbedder(default=10)),
                                client=httpx.AsyncClient(transport=httpx.MockTransport(router)),
                                config=config or fast_config())
    if no_embedder:
        svc.embedder = None
    return svc, router, store


def rows_in(store: Store, corpus: str) -> dict[str, dict]:
    return store._client.namespace(store.namespace_name(corpus)).rows  # type: ignore[attr-defined]


# --------------------------------------------------------------------------- parsers


def test_parse_arxiv_fixture():
    cands = parse_arxiv(fixture("arxiv_quantum_inequalities.xml"))
    assert [c.arxiv_id for c in cands] == ["gr-qc/9711030", "math-ph/0312046", "1404.6541"]
    first = cands[0]
    assert first.doi == "10.1103/physrevd.57.4839" and first.year == 1997
    assert first.pdf_url == "https://arxiv.org/pdf/gr-qc/9711030v1" and first.url.startswith("https://arxiv.org/abs/")
    assert "L. H. Ford" in first.authors and "negative energy" in first.abstract
    assert (first.license, first.source_key) == (None, "arxiv_gr-qc_9711030")


def test_parse_openalex_rebuilds_abstract_and_reports_cost():
    cands, cost = parse_openalex(json.loads(fixture("openalex_quantum_inequalities.json")))
    assert cost == pytest.approx(0.001)
    assert cands[0].arxiv_id == "gr-qc/9711030" and cands[0].doi == "10.1103/physrevd.57.4839"
    assert cands[0].abstract.startswith("There has been much recent work on quantum inequalities")
    assert cands[1].arxiv_id == "gr-qc/9805037"  # from the 10.48550 arXiv DOI and the ids map
    assert cands[2].license == "cc-by" and cands[2].pdf_url == PHYSLETB_PDF


def test_parse_core_s2_and_unpaywall():
    core = parse_core(json.loads(fixture("core_quantum_inequalities.json")))
    assert core[0].doi == "10.1088/0305-4470/39/40/016" and core[0].year == 2006 and core[0].license is None
    assert core[1].doi is None and core[1].url.startswith("https://core.ac.uk/works/")
    s2 = parse_semantic_scholar(json.loads(fixture("s2_synthetic_search.json")))
    assert s2[0].arxiv_id == "gr-qc/9711030" and s2[0].pdf_url is None and s2[0].abstract == ""
    assert s2[1].license == "cc-by" and s2[1].pdf_url == "https://fixture.example.org/flux.pdf"
    assert parse_unpaywall(json.loads(fixture("unpaywall_physletb_2003_07_026.json"))) == (PHYSLETB_PDF, "cc-by")
    assert parse_unpaywall({"is_oa": False}) == (None, None)


def test_identifier_normalization():
    assert normalize_doi("https://doi.org/10.1103/PhysRevD.57.4839") == "10.1103/physrevd.57.4839"
    assert normalize_arxiv("arXiv:2101.00001v3") == "2101.00001"
    assert Candidate(source="openalex", title="t", doi="10.48550/arXiv.2101.00001").arxiv_id == "2101.00001"
    assert content_hash("A  Title!", "Some text.") == content_hash("a title", "some   text")


# --------------------------------------------------------------------------- merge, admission, chunks


def test_merge_folds_the_same_work_across_sources():
    arxiv = parse_arxiv(fixture("arxiv_quantum_inequalities.xml"))
    oa, _ = parse_openalex(json.loads(fixture("openalex_quantum_inequalities.json")))
    s2 = parse_semantic_scholar(json.loads(fixture("s2_synthetic_search.json")))
    merged = merge([arxiv, oa, s2])
    first = merged[0]
    assert first.cand.arxiv_id == "gr-qc/9711030" and first.seen_in == ["arxiv", "openalex", "semantic_scholar"]
    assert first.cand.cited_by == max(c.cited_by or 0 for c in (oa[0], s2[0]))
    assert len(merged) == len(arxiv) + len(oa) + len(s2) - 2


def test_admission_is_per_corpus():
    qi = parse_arxiv(fixture("arxiv_quantum_inequalities.xml"))[0]
    assert admit(qi, CONFIG.admission["negative-energy"]).admitted
    grid = admit(qi, CONFIG.admission["energy-grid"])
    assert not grid.admitted and "topic terms" in grid.reason
    assert not admit(qi.model_copy(update={"year": 1900}), CONFIG.admission["negative-energy"]).admitted
    diet = Candidate(source="core", title="Negative energy balance in dietary studies", abstract="energy expenditure")
    assert "excluded" in admit(diet, CONFIG.admission["negative-energy"]).reason
    medical = Candidate(source="core", title="Forced oscillation technique in the detection of smoking-induced "
                        "respiratory alterations", abstract="Respiratory oscillation measurements in smokers.")
    assert "1 of 2" in admit(medical, CONFIG.admission["energy-grid"]).reason
    grid_paper = Candidate(source="arxiv", title="Forced oscillation locating in power systems",
                           abstract="Inverter-based resources and forced oscillation sources.")
    assert admit(grid_paper, CONFIG.admission["energy-grid"]).admitted
    empty = Candidate(source="core", title="Casimir", abstract="")
    assert not admit(empty, CONFIG.admission["negative-energy"]).admitted


def test_chunks_are_300_words_with_50_overlap_and_a_page():
    chunks = chunk_pages(PAGE_WORDS)
    assert [p for p, _ in chunks] == [1, 2]
    assert len(chunks[0][1].split()) == 300 and chunks[1][1].split()[0] == "p2w0"
    assert chunks[0][1].split()[-50:] == chunks[1][1].split()[:50]
    assert len(chunk_pages(PAGE_WORDS * 20, max_chunks=3)) == 3
    assert chunk_pages([]) == []


@pytest.mark.parametrize(("url", "ok"), [
    ("https://arxiv.org/pdf/1", True), ("http://arxiv.org/pdf/1", False), ("https://127.0.0.1/x", False),
    ("https://10.0.0.4/x", False), ("https://localhost/x", False), ("https://[::1]/x", False),
    ("file:///etc/passwd", False),
])
def test_pdf_urls_must_be_public_https(url, ok):
    assert is_safe_url(url) is ok


async def test_rate_limiter_spaces_requests_per_source():
    now = [100.0]
    slept: list[float] = []

    async def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    limiter = RateLimiter({"arxiv": 3.0, "openalex": 0.2}, clock=lambda: now[0], sleep=sleep)
    await limiter.wait("arxiv")
    now[0] += 1.0
    await limiter.wait("arxiv")
    await limiter.wait("openalex")
    assert slept == [pytest.approx(2.0)]
    assert CONFIG.rate["arxiv"] >= 3.0  # arXiv's published limit


async def test_fetch_pdf_extracts_pages_and_refuses_bad_responses():
    router = Router()
    http = Http(httpx.AsyncClient(transport=httpx.MockTransport(router)), RateLimiter({"pdf": 0.0}))
    pdf = await fetch_pdf(http, PHYSLETB_PDF, max_bytes=10_000_000)
    assert len(pdf.pages) == 2 and pdf.pages[1].startswith("p2w0") and len(pdf.sha256) == 64
    with pytest.raises(SourceError, match="byte limit"):
        await fetch_pdf(http, PHYSLETB_PDF, max_bytes=100)
    with pytest.raises(SourceError, match="refused URL"):
        await fetch_pdf(http, "http://arxiv.org/pdf/1", max_bytes=10_000_000)

    def redirect(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://127.0.0.1/internal.pdf"})

    bad = Http(httpx.AsyncClient(transport=httpx.MockTransport(redirect)), RateLimiter({"pdf": 0.0}))
    with pytest.raises(SourceError, match="refused URL"):
        await fetch_pdf(bad, "https://example.org/a.pdf", max_bytes=10_000_000)
    html = Http(httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text="<html>"))),
                RateLimiter({"pdf": 0.0}))
    with pytest.raises(SourceError, match="not a PDF"):
        await fetch_pdf(html, "https://example.org/a.pdf", max_bytes=10_000_000)


async def test_http_embedder_batches_documents():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json={"vectors": [unit(1)] * len(body["texts"])})

    emb = HttpEmbedder("http://embedder", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    vectors = await emb.embed_documents([f"t{i}" for i in range(130)])
    assert len(vectors) == 130 and len(vectors[0]) == VECTOR_DIM
    sizes = [len(b["texts"]) for b in seen]
    assert sum(sizes) == 130 and max(sizes) == DOCUMENT_BATCH and {b["kind"] for b in seen} == {"document"}


# --------------------------------------------------------------------------- the pipeline


async def test_discover_adds_admitted_docs_with_provenance_and_dedupes_on_rerun(tmp_path):
    svc, router, store = await make_service(tmp_path)
    req = DiscoverRequest(corpus="negative-energy", query="quantum inequalities", max_results=10)
    result = await svc.discover(req, requested_by="agent:research", epoch_id="e1")

    assert "semantic_scholar" in result.source_errors and "429" in result.source_errors["semantic_scholar"]
    added = {d.source_key: d for d in result.added}
    assert "arxiv_gr-qc_9711030" in added and added["arxiv_gr-qc_9711030"].source == "arxiv+openalex"
    full = added["arxiv_hep-th_0307102"]  # cc-by on OpenAlex, PDF fetched and chunked
    assert full.modality == "chunk" and full.license == "cc-by" and full.rows == 1 + 2
    assert all(d.modality == "abstract" for k, d in added.items() if k != "arxiv_hep-th_0307102")
    reasons = {s.title: s.reason for s in result.skipped}
    assert any("topic terms" in r for r in reasons.values())  # the CORE Bell-inequality papers

    rows = rows_in(store, "negative-energy")
    row = rows["arxiv_hep-th_0307102#0"]
    assert row["modality"] == "chunk" and row["page"] == 1 and row["license"] == "cc-by"
    assert row["source"] == "openalex" and "unpaywall" not in result.source_errors  # Unpaywall 404s are not errors
    assert row["requested_by"] == "agent:research" and row["discovery_run"] == result.run_id
    assert row["fetched_at"] and row["url"] and row["content_hash"] and row["shelf"] == "negative-energy"
    abstract = rows["arxiv_gr-qc_9711030#a"]
    assert abstract["modality"] == "abstract" and abstract["license"] == "unknown"
    assert abstract["arxiv_id"] == "gr-qc/9711030" and abstract["doi"] == "10.1103/physrevd.57.4839"

    hosts = router.hosts()
    assert hosts.count("export.arxiv.org") == 1 and hosts.count("api.semanticscholar.org") == 1
    assert all(r.headers["user-agent"].startswith("alpha-inertia-research-discovery") for r in router.requests)
    assert any(r.url.params.get("mailto") == "fixtures@example.org" for r in router.requests
               if r.url.host == "api.openalex.org")

    again = await svc.discover(req, requested_by="cli:test")
    assert again.added == [] and {s.reason for s in again.skipped} >= {"already in the store"}
    log = await svc.log.recent()
    assert [r["status"] for r in log["runs"]] == ["ok", "ok"] and len(log["docs"]) == len(result.added)
    await svc.close()


async def test_dedupe_matches_an_existing_doi_in_any_case(tmp_path):
    store = Store(FakeTurbopuffer(), FakeEmbedder())
    await store.upsert(AddItemsRequest(corpus="negative-energy", source_key="ford1998", rows=[
        ItemRow(id="ford1998#0", modality="chunk", vector=unit(3), title="Ford, Pfenning, Roman 1998",
                text="Quantum inequalities and singular energy densities.", doi="10.1103/PhysRevD.57.4839"),
    ]))
    svc, _, _ = await make_service(tmp_path, store=store)
    result = await svc.discover(DiscoverRequest(corpus="negative-energy", query="quantum inequalities", dry_run=True),
                                requested_by="cli:test")
    skipped = {s.source_key: s.reason for s in result.skipped}
    assert skipped["arxiv_gr-qc_9711030"] == "already in the store"
    assert result.dry_run and all(d.rows == 0 for d in result.added)
    assert set(rows_in(store, "negative-energy")) == {"ford1998#0"}  # dry run wrote nothing
    await svc.close()


async def test_open_pdf_from_semantic_scholar_is_chunked_under_its_license(tmp_path):
    svc, router, store = await make_service(tmp_path, router=Router(s2_ok=True))
    result = await svc.discover(DiscoverRequest(corpus="negative-energy", query="negative energy flux",
                                                sources=["semantic_scholar"]), requested_by="api")
    (doc,) = result.added
    assert doc.source_key == "doi_10.0000/fixture.0002" and doc.modality == "chunk"
    assert "fixture.example.org" in router.hosts()
    assert rows_in(store, "negative-energy")["doi_10.0000/fixture.0002#a"]["license"] == "cc-by"
    abstracts_only = await svc.discover(DiscoverRequest(corpus="quantum", query="negative energy flux",
                                                        sources=["semantic_scholar"], full_text=False),
                                        requested_by="api")
    assert abstracts_only.added == []  # not quantum-computing material
    await svc.close()


async def test_limits_and_caps_refuse_before_any_request(tmp_path):
    req = DiscoverRequest(corpus="negative-energy", query="quantum inequalities")

    svc, router, _ = await make_service(tmp_path / "a", config=fast_config(calls_per_epoch=1))
    await svc.discover(req, requested_by="agent:research", epoch_id="e1")
    n = len(router.requests)
    with pytest.raises(DiscoveryRefused, match="in this epoch"):
        await svc.discover(req, requested_by="agent:research", epoch_id="e1")
    assert len(router.requests) == n
    await svc.close()

    svc, router, _ = await make_service(tmp_path / "b", config=fast_config(new_docs_per_day=2))
    first = await svc.discover(req, requested_by="cli:test")
    assert len(first.added) == 2 and any("new-document limit" in s.reason for s in first.skipped)
    with pytest.raises(DiscoveryRefused, match="new documents already added today"):
        await svc.discover(req, requested_by="cli:test")
    await svc.close()

    svc, router, _ = await make_service(tmp_path / "c", no_embedder=True)
    with pytest.raises(DiscoveryRefused, match="embedder"):
        await svc.discover(req, requested_by="cli:test")
    assert router.requests == []
    await svc.close()

    spend = await ledger(tmp_path / "d", day_usd=0.0)
    svc, router, _ = await make_service(tmp_path / "d", spend=spend)
    with pytest.raises(DiscoveryRefused, match="spend cap"):
        await svc.discover(req, requested_by="cli:test")
    assert router.requests == []
    await svc.close()
    await spend.close()


async def test_openalex_is_skipped_once_its_free_allowance_is_used(tmp_path):
    svc, router, _ = await make_service(tmp_path, config=fast_config(openalex_usd_per_day=0.001))
    await svc.discover(DiscoverRequest(corpus="negative-energy", query="quantum inequalities", dry_run=True),
                       requested_by="cli:test")
    second = await svc.discover(DiscoverRequest(corpus="negative-energy", query="casimir", dry_run=True),
                                requested_by="cli:test")
    assert "allowance" in second.source_errors["openalex"]
    assert router.hosts().count("api.openalex.org") == 1
    await svc.close()


# --------------------------------------------------------------------------- tool, API, dashboard


async def test_tool_spec_and_refusals_are_values_not_exceptions(tmp_path):
    spec = tool_spec()
    assert spec["name"] == TOOL_NAME and "corpus" in spec["input_schema"]["properties"]
    svc, _, _ = await make_service(tmp_path, no_embedder=True)
    assert "embedder" in (await run_tool(svc, {"corpus": "negative-energy", "query": "casimir"}, agent="research"))[
        "refused"]
    bad = await run_tool(svc, {"corpus": "nope", "query": "x"}, agent="research")
    assert bad["error"] == "invalid arguments"
    await svc.close()


async def test_api_runs_discovery_and_lists_what_was_added(tmp_path):
    token = "disc-token-123456"
    headers = {"Authorization": f"Bearer {token}"}
    settings = Settings(api_token=SecretStr(token), state_dir=tmp_path, repo_dir=tmp_path)
    svc, _, store = await make_service(tmp_path)
    rt = await build_runtime(settings, store=store, providers={"fake": ScriptedProvider("fake", lambda *a: {})},
                             prices=prices(), caps=caps(), routing=routing(), discovery=svc)
    assert rt.runner.discovery is svc
    with TestClient(create_app(settings, runtime=rt)) as c:
        assert c.get("/discovery").status_code == 401
        assert c.get("/discovery", headers=headers).json() == {"runs": [], "docs": []}
        r = c.post("/discovery", json={"corpus": "negative-energy", "query": "quantum inequalities"}, headers=headers)
        assert r.status_code == 200 and r.json()["requested_by"] == "api" and r.json()["added"]
        listed = c.get("/discovery", headers=headers).json()
        assert listed["docs"][0]["namespace"] == "negative-energy" and listed["runs"][0]["status"] == "ok"
    await rt.close()


def test_dashboard_has_a_discovery_panel_without_innerhtml():
    source = (Path(__file__).resolve().parents[1] / "dashboard" / "index.html").read_text()
    assert 'id="discovery"' in source and 'api("/discovery' in source
    assert "innerHTML" not in source


def test_discovery_secrets_are_env_only(monkeypatch):
    monkeypatch.setenv("CORE_API_KEY", "core-secret-value-1")
    monkeypatch.setenv("DISCOVERY_CONTACT_EMAIL", "ops@example.org")
    s = Settings.from_env()
    assert "CORE_API_KEY" not in os.environ  # popped so no child process inherits it
    assert s.discovery_keys() == {"contact_email": "ops@example.org", "openalex_api_key": None,
                                  "s2_api_key": None, "core_api_key": "core-secret-value-1"}
    assert "core-secret-value-1" in s.secret_values()
    assert "api_key" not in (Path(__file__).resolve().parents[1] / "config" / "discovery.toml").read_text().lower()


def test_cli_parses_run_and_lists_recent(tmp_path, monkeypatch, capsys):
    args = cli.parse_args(["run", "--corpus", "energy-grid", "--max", "5", "--sources", "arxiv,core", "--dry-run",
                           "forced oscillation"])
    assert (args.corpus, args.max_results, args.sources, args.dry_run) == ("energy-grid", 5, "arxiv,core", True)
    with pytest.raises(SystemExit):
        cli.parse_args(["run", "--corpus", "nope", "x"])
    monkeypatch.setenv("RESEARCH_STATE_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as done:
        cli.main(["recent", "--json"])
    assert done.value.code == 0 and json.loads(capsys.readouterr().out) == {"runs": [], "docs": []}
