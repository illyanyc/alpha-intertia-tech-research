"""Build one immutable graph from the bulk ingest's OpenAlex metadata and the stored concept extractions.

No network calls and no model calls: everything comes from the job store and ``concepts.duckdb``. Steps:

1. papers: every in-corpus work, every other work the ingest has metadata for, and a stub for each
   reference of an in-corpus work that is not known yet (``in_corpus = false``);
2. ``cites`` from in-corpus works, ``authored_by``, ``affiliated_with``;
3. concepts merged by canonical label, ``mentions_concept``, ``concept_related`` (aggregated co-occurrence
   plus typed relations that carry their quoted span);
4. clusters by Leiden over direct citations plus sparsified bibliographic coupling, ``in_cluster``;
5. PageRank over ``cites``; ``predicted_link``, the global gap list (unlinked concept pairs by Adamic-Adar).

The new file is published by replacing ``graph/current`` only after every table is written.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import combinations, pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from pydantic import BaseModel

from research.graph import algo
from research.graph.concepts import ConceptStore, canonical, canonical_concepts, concept_id
from research.graph.source import Work, WorkSource
from research.graph.store import GraphPaths, create_build, new_build_id

MAX_GAP_CONCEPTS = 5000
MAX_PREDICTED = 500
COUPLING_MAX_CITERS = 500  # a reference cited by more corpus papers than this says little about topic
CLUSTER_NEIGHBOURS = 15  # coupling links kept per paper before clustering
DIRECT_CITATION_WEIGHT = 0.5  # on the coupling graph's cosine scale (0..1)
# Modularity's resolution limit grows with the graph, so resolution grows as sqrt(papers / this): 1 up to 5,500
# papers, ~3 at 50,000 (about 50 clusters on the energy-grid corpus).
CLUSTER_RESOLUTION_PAPERS = 5500
MIN_TERM_LIFT = 2.0  # a label term is at least this many times more common in its cluster than in the corpus
TITLE_STOPWORDS = frozenset(
    "a an and are as at based between by for from in into its of on or over the their to towards toward under "
    "using via with without new novel study studies analysis approach method methods review case paper".split())


class BuildSummary(BaseModel):
    build_id: str
    path: str
    papers: int
    in_corpus: int
    cites: int
    authors: int
    institutions: int
    concepts: int
    mentions: int
    concept_related: int
    clusters: int
    predicted_links: int


def _insert(con: Any, table: str, columns: dict[str, list[Any]], schema: pa.Schema | None = None) -> int:
    n = len(next(iter(columns.values()))) if columns else 0
    if n == 0:
        return 0
    data = pa.table(columns, schema=schema)
    con.register("_rows", data)
    try:
        con.execute(f"INSERT INTO {table} SELECT * FROM _rows")  # noqa: S608 - table names are constants
    finally:
        con.unregister("_rows")
    return n


def cluster_resolution(n: int) -> float:
    return max(1.0, math.sqrt(n / CLUSTER_RESOLUTION_PAPERS))


def _clusters(works: list[Work], idx: algo.NodeIndex) -> np.ndarray:
    """Cluster label per in-corpus work (same order as ``works``), -1 for unclustered."""
    corpus = [w for w in works if w.in_corpus]
    local = algo.NodeIndex(w.work_id for w in corpus)
    direct: list[tuple[int, int]] = []
    incidence: list[tuple[int, int]] = []
    for w in corpus:
        i = local.pos[w.work_id]
        for r in set(w.refs):
            if r in local.pos:
                direct.append((i, local.pos[r]))
            if r in idx.pos:
                incidence.append((i, idx.pos[r]))
    links = algo.coupling_graph(len(local), len(idx), incidence, k=CLUSTER_NEIGHBOURS, max_citers=COUPLING_MAX_CITERS)
    cites = algo.matrix(len(local), direct, symmetric=True)
    cites.data[:] = DIRECT_CITATION_WEIGHT
    return algo.compact_labels(algo.leiden((links + cites).tocsr(), resolution=cluster_resolution(len(local))))


def _stems(term: str) -> set[str]:
    return {w.removesuffix("s") for w in term.split()}


def _title_terms(titles: dict[int, list[str]], n: int = 3) -> dict[int, list[str]]:
    """Each cluster's most distinctive title words and bigrams, by class-based TF-IDF.

    A term scores its share of the cluster's titles times log(1 + mean term mass per cluster / the term's
    total count), so words common to the whole corpus ("power", "grid") lose to words specific to one cluster;
    a tie goes to the shorter term.
    Picked terms share no word (ignoring a plural "s") with each other.
    """
    counts: dict[int, Counter] = {}
    for k, ts in titles.items():
        c: Counter = Counter()
        for t in ts:
            words = [w if len(w) > 2 and w not in TITLE_STOPWORDS else None
                     for w in re.findall(r"[a-z][a-z0-9-]+", (t or "").lower())]
            c.update({w for w in words if w} | {f"{a} {b}" for a, b in pairwise(words) if a and b})
        counts[k] = c
    total: Counter = Counter()
    for c in counts.values():
        total.update(c)
    mean = sum(total.values()) / max(1, len(counts))
    n_titles = sum(len(ts) for ts in titles.values())
    out: dict[int, list[str]] = {}
    for k, c in counts.items():
        size, floor = len(titles[k]), max(2, 0.03 * len(titles[k]))
        scored = sorted((-cnt / size * math.log(1 + mean / total[t]), len(t.split()), t) for t, cnt in c.items()
                        if cnt >= floor and cnt / size >= MIN_TERM_LIFT * total[t] / n_titles)
        picked: list[str] = []
        for _, _, t in scored:
            if not any(_stems(t) & _stems(p) for p in picked):
                picked.append(t)
            if len(picked) == n:
                break
        out[k] = picked
    return out


def build_graph(source: WorkSource, paths: GraphPaths, *, concepts: ConceptStore | None = None,
                build_id: str | None = None, publish: bool = True, note: str = "",
                fingerprint: str = "") -> BuildSummary:
    build_id = build_id or new_build_id()
    path = paths.build_file(build_id)
    works = list(source.works())
    known = {w.work_id: w for w in works}
    corpus_ids = {w.work_id for w in works if w.in_corpus}
    for w in [w for w in works if w.in_corpus]:
        for r in w.refs:
            if r not in known:
                known[r] = Work(work_id=r)
    all_works = sorted(known.values(), key=lambda w: w.work_id)
    idx = algo.NodeIndex(w.work_id for w in all_works)

    cites = sorted({(w.work_id, r) for w in all_works if w.in_corpus for r in w.refs if r != w.work_id})
    cite_m = algo.matrix(len(idx), [(idx.pos[a], idx.pos[b]) for a, b in cites])
    pr = algo.pagerank(cite_m)

    labels = _clusters(all_works, idx)
    corpus_works = [w for w in all_works if w.in_corpus]
    cluster_of = {w.work_id: int(lab) for w, lab in zip(corpus_works, labels, strict=True) if lab >= 0}

    authors: dict[str, tuple[str, str | None]] = {}
    insts: dict[str, tuple[str, str | None, str | None]] = {}
    authored: set[tuple[str, str, int]] = set()
    affiliated: set[tuple[str, str, str]] = set()
    for w in corpus_works:
        for a in w.authorships:
            authors.setdefault(a.author_id, (a.name, a.orcid))
            authored.add((w.work_id, a.author_id, a.position))
            for inst in a.institutions:
                insts.setdefault(inst.inst_id, (inst.name, inst.ror, inst.country))
                affiliated.add((a.author_id, inst.inst_id, w.work_id))

    info: dict[str, dict] = {}
    mentions: list[tuple[str, str, str]] = []
    typed: list[tuple[str, str, str, str, str]] = []
    if concepts is not None:
        info, mentions = canonical_concepts(concepts.concepts())
        mentions = [m for m in mentions if m[0] in corpus_ids]
        for work_id, a, b, rel, quote in concepts.relations():
            ca, cb = concept_id(canonical(a)), concept_id(canonical(b))
            if work_id in corpus_ids and ca in info and cb in info and ca != cb:
                typed.append((ca, cb, rel, work_id, quote))
    by_work: dict[str, set[str]] = defaultdict(set)
    for work_id, cid, _ in mentions:
        by_work[work_id].add(cid)
    n_works = Counter(cid for cs in by_work.values() for cid in cs)
    first_year: dict[str, int] = {}
    for work_id, cs in by_work.items():
        year = known[work_id].year
        for cid in cs:
            if year and (cid not in first_year or year < first_year[cid]):
                first_year[cid] = year
    info = {cid: v for cid, v in info.items() if n_works.get(cid)}
    cooc: Counter = Counter()
    for cs in by_work.values():
        for a, b in combinations(sorted(cs), 2):
            cooc[(a, b)] += 1

    cluster_concepts: dict[int, Counter] = defaultdict(Counter)
    cluster_topics: dict[int, Counter] = defaultdict(Counter)
    cluster_size: Counter = Counter()
    cluster_titles: dict[int, list[str]] = defaultdict(list)
    cluster_corpora: dict[int, Counter] = defaultdict(Counter)
    for work_id, k in cluster_of.items():
        cluster_size[k] += 1
        if known[work_id].corpus:
            cluster_corpora[k][known[work_id].corpus] += 1
        cluster_titles[k].append(known[work_id].title)
        cluster_concepts[k].update(by_work.get(work_id, ()))
        if known[work_id].topic:
            cluster_topics[k][known[work_id].topic] += 1

    predicted = _predicted_links(info, n_works, cooc)

    con = create_build(path)
    try:
        con.execute("BEGIN")
        _insert(con, "papers", {
            "work_id": [w.work_id for w in all_works], "doc_id": [w.doc_id for w in all_works],
            "doi": [w.doi for w in all_works], "title": [w.title or None for w in all_works],
            "year": [w.year for w in all_works], "venue": [w.venue for w in all_works],
            "cited_by": [w.cited_by for w in all_works], "hop": [w.hop for w in all_works],
            "in_corpus": [w.in_corpus for w in all_works], "topic": [w.topic for w in all_works],
            "field": [w.field for w in all_works], "cluster_id": [cluster_of.get(w.work_id) for w in all_works],
            "pagerank": [float(pr[idx.pos[w.work_id]]) for w in all_works],
            "corpus": [w.corpus for w in all_works],
        }, pa.schema([("work_id", pa.string()), ("doc_id", pa.string()), ("doi", pa.string()),
                      ("title", pa.string()), ("year", pa.int32()), ("venue", pa.string()),
                      ("cited_by", pa.int32()), ("hop", pa.int32()), ("in_corpus", pa.bool_()),
                      ("topic", pa.string()), ("field", pa.string()), ("cluster_id", pa.int32()),
                      ("pagerank", pa.float64()), ("corpus", pa.string())]))
        _insert(con, "authors", {"author_id": list(authors), "name": [v[0] for v in authors.values()],
                                 "orcid": [v[1] for v in authors.values()]})
        _insert(con, "institutions", {"inst_id": list(insts), "name": [v[0] for v in insts.values()],
                                      "ror": [v[1] for v in insts.values()], "country": [v[2] for v in insts.values()]})
        _insert(con, "cites", {"src": [a for a, _ in cites], "dst": [b for _, b in cites]})
        auth = sorted(authored)
        _insert(con, "authored_by", {"work_id": [r[0] for r in auth], "author_id": [r[1] for r in auth],
                                     "position": [r[2] for r in auth]})
        aff = sorted(affiliated)
        _insert(con, "affiliated_with", {"author_id": [r[0] for r in aff], "inst_id": [r[1] for r in aff],
                                         "work_id": [r[2] for r in aff]})
        cids = sorted(info)
        _insert(con, "concepts", {
            "concept_id": cids, "label": [info[c]["label"] for c in cids], "type": [info[c]["type"] for c in cids],
            "aliases": [info[c]["aliases"] for c in cids], "n_works": [n_works[c] for c in cids],
            "first_year": [first_year.get(c) for c in cids],
        }, pa.schema([("concept_id", pa.string()), ("label", pa.string()), ("type", pa.string()),
                      ("aliases", pa.list_(pa.string())), ("n_works", pa.int32()), ("first_year", pa.int32())]))
        _insert(con, "mentions_concept", {"work_id": [m[0] for m in mentions], "concept_id": [m[1] for m in mentions],
                                          "extractor_ver": [m[2] for m in mentions]})
        related = [(a, b, "cooccurs", n, None, None) for (a, b), n in sorted(cooc.items())]
        related += [(a, b, rel, 1, wid, q) for a, b, rel, wid, q in typed]
        _insert(con, "concept_related", {
            "c1": [r[0] for r in related], "c2": [r[1] for r in related], "rel": [r[2] for r in related],
            "n_works": [r[3] for r in related], "work_id": [r[4] for r in related], "quote": [r[5] for r in related],
        }, pa.schema([("c1", pa.string()), ("c2", pa.string()), ("rel", pa.string()), ("n_works", pa.int32()),
                      ("work_id", pa.string()), ("quote", pa.string())]))
        members = sorted(cluster_of.items())
        _insert(con, "in_cluster", {"work_id": [m[0] for m in members], "cluster_id": [m[1] for m in members]},
                pa.schema([("work_id", pa.string()), ("cluster_id", pa.int32())]))
        ks = sorted(cluster_size)
        tops = {k: [info[c]["label"] for c, _ in cluster_concepts[k].most_common(5) if c in info] for k in ks}
        topic = {k: (cluster_topics[k].most_common(1)[0][0] if cluster_topics[k] else None) for k in ks}
        terms = _title_terms(cluster_titles)
        _insert(con, "clusters", {
            "cluster_id": ks, "size": [cluster_size[k] for k in ks],
            "label": [", ".join(tops[k][:3] or terms[k]) or (f"topic {topic[k]}" if topic[k] else f"cluster {k}")
                      for k in ks],
            "top_concepts": [tops[k] for k in ks], "top_topic": [topic[k] for k in ks],
            "corpus": [cluster_corpora[k].most_common(1)[0][0] if cluster_corpora[k] else None for k in ks],
        }, pa.schema([("cluster_id", pa.int32()), ("size", pa.int32()), ("label", pa.string()),
                      ("top_concepts", pa.list_(pa.string())), ("top_topic", pa.string()), ("corpus", pa.string())]))
        _insert(con, "predicted_link", {"c1": [p[0] for p in predicted], "c2": [p[1] for p in predicted],
                                        "score": [p[2] for p in predicted], "via": [p[3] for p in predicted]},
                pa.schema([("c1", pa.string()), ("c2", pa.string()), ("score", pa.float64()),
                           ("via", pa.list_(pa.string()))]))
        summary = BuildSummary(
            build_id=build_id, path=str(path), papers=len(all_works), in_corpus=len(corpus_works), cites=len(cites),
            authors=len(authors), institutions=len(insts), concepts=len(cids), mentions=len(mentions),
            concept_related=len(related), clusters=len(ks), predicted_links=len(predicted),
        )
        meta = {**{k: str(v) for k, v in summary.model_dump().items()},
                "created_at": datetime.now(UTC).isoformat(), "note": note, "source_fingerprint": fingerprint}
        _insert(con, "build_info", {"key": list(meta), "value": list(meta.values())})
        con.execute("COMMIT")
        con.execute("CHECKPOINT")
    except BaseException:
        con.close()
        path.unlink(missing_ok=True)
        raise
    con.close()
    if publish:
        paths.set_current(build_id)
    return summary


def _predicted_links(info: dict[str, dict], n_works: Counter, cooc: Counter) -> list[tuple[str, str, float, list[str]]]:
    eligible = [c for c, _ in n_works.most_common(MAX_GAP_CONCEPTS) if n_works[c] >= 2 and c in info]
    if len(eligible) < 3:
        return []
    cidx = algo.NodeIndex(sorted(eligible))
    edges = [(cidx.pos[a], cidx.pos[b]) for a, b in cooc if a in cidx.pos and b in cidx.pos]
    weights = [float(cooc[(a, b)]) for a, b in cooc if a in cidx.pos and b in cidx.pos]
    m = algo.matrix(len(cidx), edges, weights, symmetric=True)
    out = []
    for i, j, score in algo.gap_scores(m)[:MAX_PREDICTED]:
        via = [cidx.ids[b] for b, _ in algo.bridge_nodes(m, i, j)[:3]]
        out.append((cidx.ids[i], cidx.ids[j], round(score, 6), via))
    return out


def build_from_paths(paths: GraphPaths, source: WorkSource, *, with_concepts: bool = True,
                     note: str = "", fingerprint: str = "") -> BuildSummary:
    concepts = ConceptStore(paths.concepts) if with_concepts and Path(paths.concepts).exists() else None
    try:
        return build_graph(source, paths, concepts=concepts, note=note, fingerprint=fingerprint)
    finally:
        if concepts is not None:
            concepts.close()
