"""Graph layer: build from the bulk job store, concepts under the graph cap, PPR, gaps, claims, backup, API.

The fixture corpus is written through the bulk ingest's own ``JobStore`` so the graph is tested against the
stored data model. No network calls (the conftest guard fails any).
"""

import inspect
import io
import json
import random
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from agentfakes import ScriptedProvider, caps, prices, routing, seeded_store
from fakes import FakeEmbedder, FakeTurbopuffer, unit
from research.agents.base import AgentDeps
from research.api import create_app
from research.bulk.jobs import JobStore
from research.bulk.rawstore import LocalRawStore
from research.config import Settings
from research.epoch import EpochRecord, EpochSpec
from research.graph import algo, nightly
from research.graph.backup import backup_build
from research.graph.build import _clusters, _title_terms, build_graph
from research.graph.claims import ClaimStore
from research.graph.concepts import (
    ROLE,
    AbstractConcepts,
    ConceptStore,
    ExtractionSettings,
    canonical,
    clean,
    extract,
)
from research.graph.nightly import GraphJobRequest, GraphJobs, GraphUnit
from research.graph.service import GraphNotBuilt, GraphService, UnknownNode
from research.graph.source import JobStoreSource, MetaListSource, Work
from research.graph.store import GraphPaths, new_build_id
from research.models import (
    AddItemsRequest,
    EvidencePack,
    Hit,
    ItemRow,
    LeanResult,
    MathClaim,
    MechanismCard,
    ModelRun,
)
from research.models_client import ModelClient, ProviderReply, Route, Routing
from research.prompting import PromptContext, PromptLibrary, messages_within, sections
from research.runtime import build_runtime
from research.spend import CONFIG_DIR, Caps, SpendLedger
from research.store import Store
from test_epoch import TRAVEL, refusing

TOKEN = "graph-token-123456"
H = {"Authorization": f"Bearer {TOKEN}"}
GRAPH_PAGE = Path(__file__).resolve().parents[1] / "dashboard" / "graph.html"
FILLER = (" The study reports measurements, simulations and a comparison with earlier field data from several "
          "operators, with a discussion of limits and open questions for future work.")

# work -> concepts its abstract names (the scripted extractor returns these)
CONCEPTS = {
    "W1": ["inter-area oscillation", "damping controller", "grid-forming inverter"],
    "W2": ["inter-area oscillation", "damping controller", "phasor measurement"],
    "W3": ["inter-area oscillation", "grid-forming inverter"],
    "W4": ["damping controller", "phasor measurement"],
    "W5": ["inter-area oscillation", "forced oscillation"],
    "W6": ["forced oscillation", "damping controller"],
    "W7": ["casimir effect", "negative energy"],
    "W8": ["casimir effect", "quantum inequality"],
    "W9": ["negative energy", "quantum inequality"],
    "W10": ["casimir effect", "negative energy", "quantum inequality"],
    "W11": ["quantum inequality", "negative energy"],
    "W12": ["casimir effect"],
    "W13": ["inter-area oscillation", "casimir effect"],
}


def meta(wid, title, refs, *, year=2020, topic="T10305", field="Engineering", cited=10, rich=True):
    abstract = f"{title}. This paper studies " + ", ".join(CONCEPTS.get(wid, ["power systems"])) + "." + FILLER
    m = {
        "openalex_id": wid, "doi": f"10.1/{wid.lower()}", "title": title, "year": year, "cited_by": cited,
        "refs": refs, "topic": topic, "field": field, "venue": "IEEE Trans. Power Syst.",
        "authors": [f"Author {wid}", "Shared Person"], "abstract": abstract, "oa_status": "green",
        "license": "cc-by", "landing_url": None, "locations": [], "pmcid": None, "type": "article",
    }
    if rich:
        m["authorships"] = [
            {"author": {"id": f"https://openalex.org/A{wid}", "display_name": f"Author {wid}", "orcid": None},
             "institutions": [{"id": "https://openalex.org/I1", "display_name": "Grid Lab",
                               "ror": "https://ror.org/01", "country_code": "US"}]},
            {"author": {"id": "https://openalex.org/A0", "display_name": "Shared Person", "orcid": None},
             "institutions": []},
        ]
    return m


def corpus_metas():
    a = [meta("W1", "Inter-area oscillation damping", ["W2", "W3", "R1"], cited=90),
         meta("W2", "Phasor measurement for oscillation damping", ["W3", "R1", "R2"], cited=60),
         meta("W3", "Grid-forming inverters and inter-area modes", ["W4", "R1"], cited=40),
         meta("W4", "Damping controllers with phasor data", ["W5", "R2"], cited=30),
         meta("W5", "Forced oscillation sources", ["W6", "R1", "R2"], cited=20, rich=False),
         meta("W6", "Forced oscillation damping", ["W1", "R2"], cited=15, rich=False)]
    b = [meta(f"W{i}", f"Casimir negative energy study {i}", refs, topic="T99999", field="Physics and Astronomy")
         for i, refs in ((7, ["W8", "W9", "R3"]), (8, ["W9", "R3"]), (9, ["W10", "R3"]), (10, ["W11", "R3"]),
                         (11, ["W12", "R3"]), (12, ["W7", "R3"]))]
    bridge = meta("W13", "Oscillation analogies with Casimir forces", ["W1", "W7"], cited=5)
    return a + b + [bridge]


def job_store(tmp_path) -> Path:
    jobs = JobStore(tmp_path / "ingest.sqlite")
    job = jobs.create("pilot", "energy-grid", {}, 50.0)
    metas = corpus_metas()
    jobs.add_papers(job, 0, [(m["openalex_id"], m, 0) for m in metas[:6]])
    jobs.add_papers(job, 1, [(m["openalex_id"], m, 2) for m in metas[6:]])
    states = {"W1": "stored", "W2": "stored", "W3": "wanted", "W4": "stored", "W5": "kept", "W6": "stored",
              "W13": "stored"}
    for m in metas:
        jobs.mark(job, m["openalex_id"], states.get(m["openalex_id"], "stored"))
    jobs.add_papers(job, 1, [("W99", meta("W99", "Off-topic biology", ["W1"], field="Medicine"), 1)])
    jobs.mark(job, "W99", "pruned", error="field outside the allowlist")
    jobs.close()
    return tmp_path / "ingest.sqlite"


class ConceptProvider:
    """Plays the undergrad tier: returns the scripted concepts for the work named in the prompt."""

    name = "fake"

    def __init__(self, *, bad_relation: bool = True) -> None:
        self.calls: list[str] = []
        self.bad_relation = bad_relation

    async def complete(self, *, model: str, system: str, user: str, max_tokens: int) -> ProviderReply:
        assert "Abstract:" in user and "concepts" in system
        title = user.split("\n", 1)[0].removeprefix("Title: ")
        wid = next(m["openalex_id"] for m in corpus_metas() if m["title"] == title)
        self.calls.append(wid)
        labels = CONCEPTS[wid]
        body = {"concepts": [{"label": lab.title(), "type": "phenomenon"} for lab in labels] +
                [{"label": "results", "type": "quantity"}],
                "relations": []}
        if len(labels) >= 2:
            body["relations"].append({"a": labels[0], "b": labels[1], "rel": "causes",
                                      "quote": f"studies {labels[0]}, {labels[1]}"})
            if self.bad_relation:
                body["relations"].append({"a": labels[0], "b": labels[1], "rel": "limits",
                                          "quote": "a sentence that is not in the abstract"})
        return ProviderReply(text=json.dumps(body), input_tokens=100, output_tokens=300)


async def graph_client(tmp_path, provider, **cap_kw) -> ModelClient:
    ledger = await SpendLedger(prices(), caps(**cap_kw), tmp_path / "graph" / "graph-spend.sqlite").open()
    route = Routing(agents={ROLE: Route(model="fake-model", max_tokens=1200, expected_output_tokens=300)})
    return ModelClient(ledger, route, {"fake": provider})


async def built(tmp_path, *, with_concepts=True) -> GraphService:
    paths = GraphPaths(tmp_path)
    source = JobStoreSource(job_store(tmp_path))
    store = None
    if with_concepts:
        store = ConceptStore(paths.concepts)
        models = await graph_client(tmp_path, ConceptProvider())
        await extract(source.works(), store, models, run_id="r1", settings=ExtractionSettings(concurrency=2))
        await models.ledger.close()
    build_graph(source, paths, concepts=store, build_id="b1")
    if store is not None:
        store.close()
    return GraphService(paths)


def hit(hid: str, score: float, quote: str = "stored quote") -> Hit:
    return Hit(id=hid, corpus="energy-grid", modality="abstract", score=score, title=hid, citation=hid, locator="",
               quote=quote)


# ---------------------------------------------------------------------------------------------- build


async def test_build_reads_the_bulk_job_store(tmp_path):
    svc = await built(tmp_path, with_concepts=False)
    st = svc.status()
    assert st.built and st.build_id == "b1"
    con = svc._get().con
    papers = dict(con.execute("SELECT work_id, in_corpus FROM papers").fetchall())
    assert papers["W1"] and papers["W5"]  # stored and kept-not-yet-fetched are in the corpus
    assert papers["W99"] is False  # pruned: known metadata, not in the corpus
    assert papers["R1"] is False and papers["R3"] is False  # stubs for references not fetched
    docs = dict(con.execute("SELECT work_id, doc_id FROM papers").fetchall())
    assert docs["W1"] == "openalex:W1" and docs["W3"] == "openalex:W3" and docs["W5"] is None
    cites = set(con.execute("SELECT src, dst FROM cites").fetchall())
    assert ("W1", "W2") in cites and ("W13", "W7") in cites
    assert not any(src == "W99" for src, _ in cites)  # only in-corpus works contribute edges
    authors = dict(con.execute("SELECT author_id, name FROM authors").fetchall())
    assert authors["AW1"] == "Author W1" and authors["A0"] == "Shared Person"
    assert "name:author-w5" in authors  # name-only meta (older ingests) still gives authored_by edges
    assert con.execute("SELECT inst_id, ror, country FROM institutions").fetchall() == [("I1", "01", "US")]
    assert con.execute("SELECT COUNT(*) FROM affiliated_with WHERE inst_id = 'I1'").fetchone()[0] >= 4
    svc.close()


async def test_clusters_split_topics_and_pagerank_favours_cited_works(tmp_path):
    svc = await built(tmp_path, with_concepts=False)
    con = svc._get().con
    cluster = dict(con.execute("SELECT work_id, cluster_id FROM papers WHERE in_corpus").fetchall())
    grid = {cluster[w] for w in ("W1", "W2", "W3", "W4", "W6")}
    casimir = {cluster[w] for w in ("W7", "W8", "W9", "W10", "W11", "W12")}
    assert len(grid) == 1 and len(casimir) == 1 and grid != casimir and None not in grid | casimir
    ranks = dict(con.execute("SELECT work_id, pagerank FROM papers").fetchall())
    assert ranks["R3"] > ranks["W13"]  # cited by six corpus papers vs by none
    views = svc.clusters()
    assert {v.size for v in views} >= {6} and all(v.label for v in views)
    svc.close()


TOPIC_WORDS = ["turbine", "hvdc", "microgrid", "battery", "inertia", "oscillation"]


def test_clusters_split_a_single_field_corpus_without_a_giant_cluster():
    """One field, six sub-topics, hub references every paper cites, half-hubs shared across topics, and noise."""
    rng = random.Random(7)  # noqa: S311 - fixture data
    topics, per, pool = 6, 40, 30
    corpus = []
    for t in range(topics):
        for p in range(per):
            refs = [f"R{t}-{j}" for j in rng.sample(range(pool), 8)] + ["HUB1", "HUB2", "HUB3", f"HALF{t % 2}"]
            refs += [f"R{rng.randrange(topics)}-{rng.randrange(pool)}" for _ in range(2)]
            corpus.append(Work(work_id=f"W{t}-{p:02d}", in_corpus=True, topic=f"T{t}", refs=refs,
                               title=f"Grid {TOPIC_WORDS[t]} control, part {p}"))
    known = {w.work_id: w for w in corpus}
    for w in corpus:
        for r in w.refs:
            known.setdefault(r, Work(work_id=r))
    works = sorted(known.values(), key=lambda w: w.work_id)
    idx = algo.NodeIndex(w.work_id for w in works)
    labels = _clusters(works, idx)
    in_corpus = [w for w in works if w.in_corpus]
    sizes = Counter(labels.tolist())
    assert -1 not in sizes and 4 <= len(sizes) <= 12
    assert max(sizes.values()) <= 0.25 * len(in_corpus)
    for k in sizes:
        members = Counter(w.topic for w, lab in zip(in_corpus, labels, strict=True) if lab == k)
        assert members.most_common(1)[0][1] >= 0.9 * sizes[k]
    assert (_clusters(works, idx) == labels).all()
    titles: dict[int, list[str]] = {}
    for w, lab in zip(in_corpus, labels, strict=True):
        titles.setdefault(int(lab), []).append(w.title)
    for k, terms in _title_terms(titles).items():
        topic = Counter(w.topic for w, lab in zip(in_corpus, labels, strict=True) if lab == k).most_common(1)[0][0]
        assert terms[0] == TOPIC_WORDS[int(topic[1:])] and not {"grid", "control"} & set(terms), terms


async def test_builds_are_immutable_and_published_atomically(tmp_path):
    paths = GraphPaths(tmp_path)
    source = MetaListSource([(m, 0, "stored") for m in corpus_metas()])
    build_graph(source, paths, build_id="b1")
    with pytest.raises(FileExistsError):
        build_graph(source, paths, build_id="b1")
    build_graph(source, paths, build_id="b2", publish=False)
    assert paths.current() == "b1"
    build_graph(source, paths, build_id="b3")
    assert paths.current() == "b3"
    with pytest.raises(ValueError):
        paths.build_file("../etc")


# ---------------------------------------------------------------------------------------------- concepts


def test_clean_keeps_only_quoted_relations_and_specific_concepts():
    abstract = "We show that inter-area oscillation limits transfer capacity in weak grids."
    raw = AbstractConcepts.model_validate({
        "concepts": [{"label": "Inter-area oscillations", "type": "phenomenon"},
                     {"label": "transfer capacity", "type": "quantity"},
                     {"label": "Results", "type": "quantity"},
                     {"label": "inter-area oscillation", "type": "phenomenon"}],
        "relations": [
            {"a": "inter-area oscillations", "b": "transfer capacity", "rel": "limits",
             "quote": "inter-area   oscillation limits transfer capacity"},
            {"a": "inter-area oscillation", "b": "transfer capacity", "rel": "causes", "quote": "not in the text"},
            {"a": "inter-area oscillation", "b": "weak grid", "rel": "enables", "quote": "in weak grids"},
        ]})
    out = clean(raw, abstract)
    assert [c.label for c in out.concepts] == ["Inter-area oscillations", "transfer capacity"]
    assert [(r.rel, r.quote) for r in out.relations] == [
        ("limits", "inter-area   oscillation limits transfer capacity")]
    assert canonical("Grid-Forming Inverters") == canonical("grid-forming inverter")


async def test_extraction_is_charged_to_the_graph_ledger_only(tmp_path):
    paths = GraphPaths(tmp_path)
    works = JobStoreSource(job_store(tmp_path)).works()
    provider = ConceptProvider()
    models = await graph_client(tmp_path, provider)
    store = ConceptStore(paths.concepts)
    report = await extract(works, store, models, run_id="r1", settings=ExtractionSettings(concurrency=3))
    in_corpus = {w.work_id for w in works if w.in_corpus}
    assert report.extracted == len(in_corpus) == len(set(provider.calls)) and report.stopped is None
    assert "W99" not in provider.calls  # pruned works are not extracted
    assert report.spend_usd == pytest.approx(len(in_corpus) * (100 * 1e-6 + 300 * 2e-6))
    assert not (tmp_path / "spend.sqlite").exists()  # the epoch ledger was never touched
    rels = store.relations()
    assert rels and all("not in the abstract" not in r[4] for r in rels)
    again = await extract(works, store, models, run_id="r2")
    assert again.candidates == 0  # extractions persist; nothing is paid for twice
    store.close()
    await models.ledger.close()


async def test_extraction_stops_cleanly_at_the_graph_cap(tmp_path):
    works = JobStoreSource(job_store(tmp_path)).works()
    provider = ConceptProvider()
    models = await graph_client(tmp_path, provider, epoch_usd=0.003)
    store = ConceptStore(GraphPaths(tmp_path).concepts)
    report = await extract(works, store, models, run_id="r1", settings=ExtractionSettings(concurrency=1))
    assert 1 <= report.extracted < report.candidates and report.stopped.startswith("spend cap")
    assert report.spend_usd <= 0.003
    assert len(store.done()) == report.extracted == len(provider.calls)
    store.close()
    await models.ledger.close()


# ---------------------------------------------------------------------------------------------- discovery


async def test_concepts_cooccurrence_gaps_and_bridges(tmp_path):
    svc = await built(tmp_path)
    con = svc._get().con
    labels = {r[0] for r in con.execute("SELECT label FROM concepts").fetchall()}
    assert "Inter-Area Oscillation" in labels and not any(lab.lower() == "results" for lab in labels)
    typed = con.execute("SELECT rel, quote FROM concept_related WHERE rel <> 'cooccurs'").fetchall()
    assert typed and all(q.startswith("studies ") for _, q in typed)
    gfi, pmu = svc.resolve_concept("grid-forming inverters"), svc.resolve_concept("Phasor Measurement")
    pairs = {frozenset((g.a.concept_id, g.b.concept_id)) for g in svc.gaps(n=50)}
    assert frozenset((gfi, pmu)) in pairs  # never co-occur, share two neighbours
    focused = svc.gaps(concept="grid-forming inverter")
    partner = {(g.b if g.a.concept_id == gfi else g.a).label: g for g in focused}
    assert set(partner) == {"Phasor Measurement", "Forced Oscillation"}
    assert set(partner["Phasor Measurement"].via) == {"Inter-Area Oscillation", "Damping Controller"}
    br = svc.bridges("grid-forming inverter", "phasor measurement")
    assert not br.direct and {b.concept.label for b in br.bridges} == {"Inter-Area Oscillation", "Damping Controller"}
    assert all(b.works_ab and b.works_bc for b in br.bridges) and "not evidence" in br.note
    assert {c for c, _ in svc.concepts_in_text("Do grid-forming inverters damp inter-area oscillations?")} == \
        {gfi, svc.resolve_concept("inter-area oscillation")}
    with pytest.raises(UnknownNode):
        svc.resolve_concept("warp drive")
    svc.close()


async def test_rerank_reorders_store_hits_without_touching_them(tmp_path):
    svc = await built(tmp_path)
    hits = [hit("openalex:W12#a", 1.0, "q12"), hit("openalex:W1#3", 0.95, "q1"), hit("openalex:W2#a", 0.9, "q2"),
            hit("openalex:W3#a", 0.85, "q3"), hit("seed:unknown#0", 0.8, "q?")]
    out = svc.rerank(hits)
    assert sorted(id(h) for h in out) == sorted(id(h) for h in hits)  # same objects, nothing added or dropped
    assert {h.id: h.quote for h in out} == {h.id: h.quote for h in hits}
    assert out[0].id == "openalex:W1#3"  # connected to the other grid hits, so it overtakes the lone W12 hit
    assert out[-1].id == "seed:unknown#0"
    exp = svc.expand(hits[1:4], k=3)
    assert exp.neighbours and all(n.in_corpus and n.work_id not in {"W1", "W2", "W3"} for n in exp.neighbours)
    assert "not evidence" in exp.note
    svc.close()


async def test_neighbors_and_views(tmp_path):
    svc = await built(tmp_path)
    assert [w.work_id for w in svc.neighbors("W1", "cites")] and \
        {w.work_id for w in svc.neighbors("W1", "cites")} == {"W2", "W3", "R1"}
    assert {w.work_id for w in svc.neighbors("W1", "cited_by")} == {"W6", "W13"}
    assert "W3" in {w.work_id for w in svc.neighbors("W2", "co_cited")}
    assert "W2" in {w.work_id for w in svc.neighbors("W1", "coupled")}
    assert "W2" in {w.work_id for w in svc.neighbors("W1", "cluster")}
    view = svc.neighbourhood("paper:W1")
    kinds = {e.kind for e in view.edges}
    assert {"cites", "mentions_concept", "in_cluster"} <= kinds and view.center == "paper:W1"
    ids = {n.id for n in view.nodes}
    assert all(e.source in ids and e.target in ids for e in view.edges)
    cview = svc.neighbourhood(f"concept:{svc.resolve_concept('casimir effect')}")
    assert any(n.type == "paper" for n in cview.nodes)
    assert any(e.kind.startswith("concept_related") for e in cview.edges)
    kview = svc.neighbourhood("cluster:0")
    assert kview.nodes[0].center and any(e.kind == "cites" for e in kview.edges)
    found = svc.search_nodes("casimir")
    assert found[0].type == "concept" and any(n.id == "paper:W7" for n in found)
    with pytest.raises(UnknownNode):
        svc.neighbourhood("paper:W404")
    svc.close()


async def test_prior_art_combines_vector_and_citation_proximity(tmp_path):
    tp = FakeTurbopuffer()
    store = Store(tp, FakeEmbedder(default=3))
    for wid in ("W2", "W4"):
        await store.upsert(AddItemsRequest(corpus="energy-grid", source_key=f"openalex:{wid}", rows=[
            ItemRow(id=f"openalex:{wid}#a", modality="abstract", vector=unit(3), title=wid,
                    text="phasor measurement damping controller")]))
    svc = await built(tmp_path)
    svc.store = store
    refs = await svc.prior_art("energy-grid", "A damping controller from phasor measurement units")
    assert {r.work_id for r in refs} >= {"W2", "W4"}
    assert any(r.why == "vector + citation" for r in refs) and all(r.in_corpus for r in refs)
    svc.close()


# ---------------------------------------------------------------------------------------------- claims


def record(epoch_id: str, outcome: str, *, matched: bool = False, pack_ok: bool = True) -> EpochRecord:
    card = MechanismCard(
        corpus="energy-grid", phenomenon="grid-forming inverters damp inter-area oscillation", refused=False,
        statement="Grid-forming inverter damping raises inter-area oscillation damping ratio.", steps=["s"],
        constraints=[], supported_by=["openalex:W1#3", "not-in-pack#0"], ruled_out_by=["openalex:W2#a"],
        falsifier="f", math_claims=[MathClaim(kind="pure_math", english="ratio bound", status="proved",
                                              lean_statement="theorem t : True := trivial")],
        inputs=[], predictions={"zeta": 0.1}, prediction_units={"zeta": "1"}, confidence="low")
    return EpochRecord.model_validate({
        "epoch_id": epoch_id, "spec": EpochSpec(corpus="energy-grid", phenomenon=card.phenomenon),
        "prompt_version": 3, "git_rev": "abc", "started_at": "2026-12-09T10:00:00+00:00", "outcome": outcome,
        "pack": EvidencePack(corpus="energy-grid", phenomenon=card.phenomenon,
                             support=[hit("openalex:W1#3", 1.0, "quote one")],
                             contradict=[hit("openalex:W2#a", 0.5, "quote two")], context=[], gaps=[]),
        "card": card, "lean": LeanResult(required=True, files=[], ok=True, log_excerpt=""),
        "model": ModelRun(required=True, notebook="nb", library="numpy", predicted={"zeta": 0.1},
                          observed={"zeta": 0.1 if matched else 0.5}, matched=matched, log_excerpt=""),
        "checks": [{"name": "Pack", "passed": pack_ok}],
    })


async def test_claims_are_nodes_with_gate_derived_status(tmp_path):
    svc = await built(tmp_path)
    ids = svc.record_epoch(record("e1", "blocked"))
    assert ids == ["e1:main", "e1:math0"]
    svc.record_epoch(record("e2", "matched", matched=True))
    assert svc.record_epoch(record("e3", "error")) == []  # no gated result, nothing written
    hist = svc.claim_history(concept="grid-forming inverter")
    by_id = {c.claim_id: c for c in hist}
    assert by_id["e1:main"].status == "refuted" and by_id["e2:main"].status == "supported"
    assert by_id["e1:math0"].status == "supported" and by_id["e1:math0"].kind == "pure_math"
    assert "Grid-Forming Inverter" in by_id["e1:main"].concepts
    con = svc.claims._con
    sup = con.execute("SELECT hit_id, verdict FROM supports WHERE claim_id = 'e1:main' ORDER BY hit_id").fetchall()
    assert sup == [("openalex:W1#3", "supports"), ("openalex:W2#a", "refutes")]  # only hits in the pack
    assert con.execute("SELECT parent_id FROM derived_from WHERE claim_id = 'e1:math0'").fetchall() == [("e1:main",)]
    svc.record_epoch(record("e4", "blocked", pack_ok=False))
    assert con.execute("SELECT COUNT(*) FROM supports WHERE claim_id = 'e4:main'").fetchone()[0] == 0
    hints = svc.pi_hints("energy-grid", "Can grid-forming inverters damp inter-area oscillations?")
    assert any(h.startswith("claim history: [refuted]") for h in hints)
    assert any(h.startswith("unexplored pair:") for h in hints)
    svc.close()


def test_claim_store_works_without_a_build(tmp_path):
    claims = ClaimStore(tmp_path / "claims.duckdb")
    assert claims.record_epoch(record("e1", "refused")) == ["e1:main", "e1:math0"]
    assert [c.status for c in claims.history(text="damp")] == ["refused", "refused"]
    claims.close()


# ---------------------------------------------------------------------------------------------- backup


async def test_backup_writes_parquet_per_table_to_the_raw_store(tmp_path):
    svc = await built(tmp_path)
    raw = LocalRawStore(tmp_path / "raw")
    manifest = await backup_build(svc.paths.build_file("b1"), "b1", raw)
    assert manifest.backend == "local" and set(manifest.objects) >= {"papers", "cites", "concepts", "in_cluster"}
    papers = pq.read_table(io.BytesIO(await raw.get("graph/b1/papers.parquet")))
    assert papers.num_rows == manifest.objects["papers"]["rows"] and "pagerank" in papers.column_names
    assert json.loads(await raw.get("graph/b1/manifest.json"))["build_id"] == "b1"
    svc.close()


# ---------------------------------------------------------------------------------------------- prompts, agents


def test_graph_hints_are_labelled_and_dropped_first():
    ctx = PromptContext(corpus="energy-grid", phenomenon="p", task="t", graph_hints=["unexplored pair: a + b"])
    text = "\n\n".join(sections("pi", ctx, PromptLibrary()))
    assert "hints, not evidence" in text and "never a citation" in text and "unexplored pair: a + b" in text
    _, user = messages_within("pi", ctx, lambda prompt: "unexplored pair" not in prompt, PromptLibrary())
    assert "unexplored pair" not in user


async def test_agent_graph_helpers_fall_back_when_the_graph_fails(tmp_path):
    class Broken:
        def rerank(self, hits):
            raise GraphNotBuilt("boom")

        def pi_hints(self, corpus, phenomenon):
            raise RuntimeError("boom")

    store, _ = await seeded_store()
    deps = AgentDeps(epoch_id="e", store=store, models=None, prompts=PromptLibrary(), graph=Broken())  # type: ignore[arg-type]
    hits = [hit("a", 1.0), hit("b", 0.5)]
    assert await deps.graph_rerank(hits) is hits
    assert await deps.pi_graph_hints("energy-grid", "p") == []


async def test_epoch_runner_writes_claims_after_the_manifest(tmp_path):
    store, _ = await seeded_store()
    settings = Settings(api_token=SecretStr(TOKEN), state_dir=tmp_path, repo_dir=tmp_path)
    rt = await build_runtime(settings, store=store, providers={"fake": ScriptedProvider("fake", refusing)},
                             prices=prices(), caps=caps(), routing=routing())
    rec = await rt.runner.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL))
    assert rec.outcome == "refused"
    hist = rt.graph.claim_history(text="past")
    assert [(c.claim_id, c.status) for c in hist] == [(f"{rec.epoch_id}:main", "refused")]
    await rt.close()


# ---------------------------------------------------------------------------------------------- API


async def test_graph_api_and_page(tmp_path):
    settings = Settings(api_token=SecretStr(TOKEN), state_dir=tmp_path, repo_dir=tmp_path)
    store, _ = await seeded_store()
    with TestClient(create_app(settings, store=store)) as c:
        assert c.get("/graph/status").status_code == 401
        assert c.get("/graph/status", headers=H).json()["built"] is False
        assert c.get("/graph/clusters", headers=H).status_code == 409
        page = c.get("/graph")
        assert page.status_code == 200 and "frame-ancestors 'none'" in page.headers["content-security-policy"]
    (await built(tmp_path)).close()
    with TestClient(create_app(settings, store=store)) as c:
        st = c.get("/graph/status", headers=H).json()
        assert st["built"] and st["info"]["in_corpus"] == "13" and st["spend"]["month_usd"] > 0
        view = c.get("/graph/neighbourhood", params={"node": "paper:W1"}, headers=H).json()
        assert view["center"] == "paper:W1" and "not evidence" in view["note"]
        assert c.get("/graph/neighbourhood", params={"node": "paper:W404"}, headers=H).status_code == 404
        assert c.get("/graph/clusters", headers=H).json()["items"]
        gaps = c.get("/graph/gaps", params={"concept": "grid-forming inverter"}, headers=H).json()["items"]
        assert gaps and gaps[0]["via"]
        br = c.get("/graph/bridges", params={"a": "grid-forming inverter", "c": "phasor measurement"}, headers=H)
        assert br.status_code == 200 and br.json()["bridges"]
        assert c.get("/graph/search", params={"q": "casimir"}, headers=H).json()["items"]
        assert c.get("/graph/neighbors/W1", params={"kind": "cited_by"}, headers=H).json()["items"]
        exp = c.post("/graph/expand", json={"hits": [hit("openalex:W1#a", 1.0).model_dump()], "k": 2}, headers=H)
        assert exp.status_code == 200 and exp.json()["hit_ids"] == ["openalex:W1#a"]
        assert c.get("/graph/claims", headers=H).json()["items"] == []
    source = GRAPH_PAGE.read_text()
    assert "innerHTML" not in source and "insertAdjacentHTML" not in source and "eval(" not in source
    assert "localStorage" not in source and "hints, not evidence" in source


async def test_unbuilt_graph_can_be_built_from_the_page(tmp_path):
    """A host whose scheduler never ran the graph job has no build; the page offers a free build instead of
    blank panels."""
    settings = Settings(api_token=SecretStr(TOKEN), state_dir=tmp_path, repo_dir=tmp_path)
    job_store(tmp_path)
    store, _ = await seeded_store()
    with TestClient(create_app(settings, store=store)) as c:
        assert c.get("/graph/status", headers=H).json()["built"] is False
        assert c.get("/graph/jobs", headers=H).json() is None
        started = c.post("/graph/jobs", json={"concepts": False, "backup": False}, headers=H).json()["started"]
        assert started["status"] == "running"
        for _ in range(200):
            job = c.get("/graph/jobs", headers=H).json()
            if job["status"] != "running":
                break
            time.sleep(0.05)  # noqa: ASYNC251 - polls the sync TestClient
        assert job["status"] == "done" and job["concepts"] is None, job
        st = c.get("/graph/status", headers=H).json()
        assert st["built"] and st["info"]["in_corpus"] == "13"
        assert c.get("/graph/clusters", headers=H).json()["items"]
    page = GRAPH_PAGE.read_text()
    assert 'id="unbuilt"' in page and "Build graph now" in page
    assert 'api("/graph/jobs", { method: "POST", body: JSON.stringify({ concepts: false }) })' in page


class FakeUnit:
    """Stands in for systemd: started instances run until the test ends them."""

    available = True
    name = staticmethod(GraphUnit.name)

    def __init__(self, *, refuse: bool = False) -> None:
        self.started: list[str] = []
        self.active: set[str] = set()
        self.refuse = refuse

    def start(self, job_id: str) -> None:
        if self.refuse:
            raise RuntimeError("Interactive authentication required.")
        self.name(job_id)
        self.started.append(job_id)
        self.active.add(job_id)

    def running(self, job_id: str) -> bool:
        return job_id in self.active


async def test_graph_jobs_run_as_units_and_outlive_an_api_restart(tmp_path):
    db, paths, unit = job_store(tmp_path), GraphPaths(tmp_path), FakeUnit()
    started = GraphJobs(paths, db, unit=unit).trigger(GraphJobRequest(concepts=False, backup=False)).started
    job_id = started.job_id
    assert started.status == "running" and unit.started == [job_id]
    request = (paths.root / "requests" / f"{job_id}.json").read_text()
    assert GraphJobRequest.model_validate_json(request).concepts is False
    # a deploy restarts the API: the new process still sees the unit's job and does not start a second one
    restarted = GraphJobs(paths, db, unit=unit)
    assert restarted.running is not None and restarted.running.job_id == job_id
    assert restarted.trigger(GraphJobRequest()).started.job_id == job_id and unit.started == [job_id]
    # the unit's process (research-graph unit-job) runs the request and writes the result
    result = await GraphJobs(paths, db).run_unit_job(job_id)
    unit.active.discard(job_id)
    assert result.status == "done" and result.build is not None and paths.current() == result.build.build_id
    assert not (paths.root / "requests" / f"{job_id}.json").exists()
    assert restarted.running is None and restarted.last().job_id == job_id


async def test_graph_unit_that_dies_or_cannot_start_is_reported_failed(tmp_path, monkeypatch):
    db, paths = job_store(tmp_path), GraphPaths(tmp_path)
    refused = GraphJobs(paths, db, unit=FakeUnit(refuse=True)).trigger(GraphJobRequest(concepts=False)).started
    assert refused.status == "failed" and "authentication" in refused.reason
    unit = FakeUnit()
    jobs = GraphJobs(paths, db, unit=unit)
    job_id = jobs.trigger(GraphJobRequest(concepts=False)).started.job_id
    unit.active.clear()  # killed (OOM, reboot) before writing a result
    assert jobs.running is not None  # still inside the start grace
    monkeypatch.setattr(nightly, "START_GRACE_S", 0)
    assert jobs.running is None
    last = jobs.last()
    assert last.job_id == job_id and last.status == "failed" and "ended without a result" in last.reason


def test_graph_unit_names_are_job_ids_only():
    assert GraphUnit.name(new_build_id()).startswith("research-graph@")
    for bad in ("2026-12-10", "../x", "20261210T020834022638Z.service x", ""):
        with pytest.raises(ValueError):
            GraphUnit.name(bad)
    assert not GraphUnit().available  # tests never see the droplet's template (conftest)


def test_graph_caps_are_separate_and_confirmed():
    graph = Caps.load(CONFIG_DIR / "graph-caps.toml")
    assert graph.confirmed and graph.month_usd <= 50
    assert Routing.load().agents[ROLE].tier == "undergrad"
    assert inspect.iscoroutinefunction(extract)
