"""Read side of the graph: the tools agents and the dashboard use. All read-only except ``record_epoch``.

* ``rerank`` / ``expand``: personalized PageRank (HippoRAG-style) over citations and paper-concept edges,
  seeded by Turbopuffer hits. Reranking reorders store hits; it never adds a hit or changes a quote.
* ``neighbors``: cites, cited-by, co-cited, coupled, same cluster.
* ``bridges``: ABC literature-based-discovery paths between two concepts, with the works carrying each link.
* ``gaps``: unlinked concept pairs with high Adamic-Adar scores (global list precomputed per build).
* ``prior_art``: nearest prior works by vector plus citation proximity, shown beside a novelty verdict.
* ``claim_history``: earlier epoch claims on the same concepts.

Everything this module returns is a hint. A graph path is never evidence and never a citation.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import duckdb
import numpy as np
from pydantic import BaseModel, Field
from scipy import sparse

from research.graph import algo
from research.graph.claims import ClaimStore, ClaimView
from research.graph.concepts import canonical
from research.graph.store import GraphPaths, open_build
from research.models import Hit, MechanismCard, SearchFilters, SearchRequest
from research.spend import CONFIG_DIR
from research.store import Store

NOT_EVIDENCE = "Graph output is a hint, not evidence: cite only quoted store hits that pass quote-match."
NeighborKind = Literal["cites", "cited_by", "co_cited", "coupled", "cluster"]
MAX_NGRAM = 6


class WorkRef(BaseModel):
    work_id: str
    doc_id: str | None = None
    title: str | None = None
    year: int | None = None
    doi: str | None = None
    in_corpus: bool = False
    cluster_id: int | None = None
    score: float = 0.0
    why: str = ""


class ConceptRef(BaseModel):
    concept_id: str
    label: str
    type: str | None = None
    n_works: int = 0


class Bridge(BaseModel):
    concept: ConceptRef
    score: float
    works_ab: list[WorkRef] = Field(default_factory=list)
    works_bc: list[WorkRef] = Field(default_factory=list)


class BridgeResult(BaseModel):
    a: ConceptRef
    c: ConceptRef
    direct: bool
    bridges: list[Bridge]
    note: str = NOT_EVIDENCE


class Gap(BaseModel):
    a: ConceptRef
    b: ConceptRef
    score: float
    via: list[str] = Field(default_factory=list)


class ExpandResult(BaseModel):
    hit_ids: list[str]
    neighbours: list[WorkRef]
    note: str = NOT_EVIDENCE


class ViewNode(BaseModel):
    id: str
    type: Literal["paper", "concept", "cluster", "author"]
    label: str
    cluster: int | None = None
    weight: float = 0.0
    year: int | None = None
    doc_id: str | None = None
    in_corpus: bool = True
    center: bool = False


class ViewEdge(BaseModel):
    source: str
    target: str
    kind: str


class GraphView(BaseModel):
    center: str
    nodes: list[ViewNode]
    edges: list[ViewEdge]
    note: str = NOT_EVIDENCE


class ClusterView(BaseModel):
    cluster_id: int
    size: int
    label: str
    top_concepts: list[str]
    top_topic: str | None


class GraphStatus(BaseModel):
    built: bool
    build_id: str | None = None
    info: dict[str, str] = Field(default_factory=dict)
    claims: dict[str, int] = Field(default_factory=dict)
    spend: dict[str, float] = Field(default_factory=dict)
    note: str = NOT_EVIDENCE


class GraphNotBuilt(RuntimeError):
    pass


class UnknownNode(KeyError):
    pass


@dataclass
class Loaded:
    build_id: str
    con: duckdb.DuckDBPyConnection
    papers: algo.NodeIndex
    concepts: algo.NodeIndex
    walk: sparse.csr_matrix  # papers then concepts, symmetric: citations + mentions
    cooc: sparse.csr_matrix  # concepts, symmetric, weight = co-occurring works
    in_corpus: np.ndarray
    doc_to_work: dict[str, str] = field(default_factory=dict)
    label_key: dict[str, str] = field(default_factory=dict)
    concept_info: dict[str, ConceptRef] = field(default_factory=dict)


_INDEXED = "(SELECT work_id, (row_number() OVER (ORDER BY work_id) - 1)::BIGINT AS i FROM papers)"
_CINDEXED = "(SELECT concept_id, (row_number() OVER (ORDER BY concept_id) - 1)::BIGINT AS i FROM concepts)"


def _pairs(con: duckdb.DuckDBPyConnection, sql: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    res = con.execute(sql).fetchnumpy()
    a, b = res["a"].astype(np.int64), res["b"].astype(np.int64)
    w = res["w"].astype(np.float64) if "w" in res else np.ones(len(a))
    return a, b, w


def _load(build_id: str, path: Path) -> Loaded:
    con = open_build(path)
    paper_rows = con.execute("SELECT work_id, in_corpus, doc_id FROM papers ORDER BY work_id").fetchall()
    papers = algo.NodeIndex(r[0] for r in paper_rows)
    concept_rows = con.execute(
        "SELECT concept_id, label, type, aliases, n_works FROM concepts ORDER BY concept_id").fetchall()
    concepts = algo.NodeIndex(r[0] for r in concept_rows)
    p, c = len(papers), len(concepts)
    ca, cb, _ = _pairs(con, f"SELECT s.i AS a, d.i AS b FROM cites JOIN {_INDEXED} s ON s.work_id = cites.src "  # noqa: S608
                            f"JOIN {_INDEXED} d ON d.work_id = cites.dst")
    ma, mb, _ = _pairs(con, f"SELECT w.i AS a, k.i AS b FROM mentions_concept m JOIN {_INDEXED} w USING (work_id) "  # noqa: S608
                            f"JOIN {_CINDEXED} k USING (concept_id)")
    oa, ob, ow = _pairs(con, f"SELECT x.i AS a, y.i AS b, r.n_works AS w FROM concept_related r "  # noqa: S608
                             f"JOIN {_CINDEXED} x ON x.concept_id = r.c1 JOIN {_CINDEXED} y ON y.concept_id = r.c2 "
                             "WHERE r.rel = 'cooccurs'")
    n = p + c
    src = np.concatenate([ca, ma])
    dst = np.concatenate([cb, mb + p])
    walk = sparse.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    walk = (walk + walk.T).tocsr()
    walk.data[:] = 1.0
    cooc = sparse.csr_matrix((ow, (oa, ob)), shape=(c, c))
    cooc = (cooc + cooc.T).tocsr()
    label_key: dict[str, str] = {}
    info: dict[str, ConceptRef] = {}
    for cid, label, ctype, aliases, n_works in concept_rows:
        info[cid] = ConceptRef(concept_id=cid, label=label, type=ctype, n_works=n_works or 0)
        for name in [label, *(aliases or [])]:
            label_key.setdefault(canonical(name), cid)
    return Loaded(
        build_id=build_id, con=con, papers=papers, concepts=concepts, walk=walk, cooc=cooc,
        in_corpus=np.array([bool(r[1]) for r in paper_rows], dtype=bool),
        doc_to_work={r[2]: r[0] for r in paper_rows if r[2]}, label_key=label_key, concept_info=info,
    )


def _work_ref(row: tuple, score: float = 0.0, why: str = "") -> WorkRef:
    return WorkRef(work_id=row[0], doc_id=row[1], title=row[2], year=row[3], doi=row[4], in_corpus=bool(row[5]),
                   cluster_id=row[6], score=float(score), why=why)


_WORK_COLS = "p.work_id, p.doc_id, p.title, p.year, p.doi, p.in_corpus, p.cluster_id"


class GraphService:
    def __init__(self, paths: GraphPaths, store: Store | None = None, *,
                 caps_path: Path = CONFIG_DIR / "graph-caps.toml") -> None:
        self.paths = paths
        self.store = store
        self.claims = ClaimStore(paths.claims)
        self._caps_path = caps_path
        self._lock = threading.RLock()
        self._loaded: Loaded | None = None

    def close(self) -> None:
        with self._lock:
            if self._loaded is not None:
                self._loaded.con.close()
                self._loaded = None
        self.claims.close()

    # ------------------------------------------------------------------ loading

    def _get(self) -> Loaded:
        build_id = self.paths.current()
        if build_id is None:
            raise GraphNotBuilt("no graph build yet: run `research-graph build`")
        with self._lock:
            if self._loaded is None or self._loaded.build_id != build_id:
                if self._loaded is not None:
                    self._loaded.con.close()
                self._loaded = _load(build_id, self.paths.build_file(build_id))
            return self._loaded

    @property
    def built(self) -> bool:
        return self.paths.current() is not None

    def _rows(self, sql: str, args: list[Any] | None = None) -> list[tuple]:
        g = self._get()
        with self._lock:
            return g.con.execute(sql, args or []).fetchall()

    def status(self) -> GraphStatus:
        spend = self._spend()
        try:
            claims = self.claims.counts()
        except duckdb.IOException:  # held by the API process
            claims = {}
        if not self.built:
            return GraphStatus(built=False, claims=claims, spend=spend)
        g = self._get()
        info = dict(self._rows("SELECT key, value FROM build_info"))
        return GraphStatus(built=True, build_id=g.build_id, info=info, claims=claims, spend=spend)

    def _spend(self) -> dict[str, float]:
        try:
            caps = tomllib.loads(self._caps_path.read_text())
        except FileNotFoundError:
            caps = {}
        out = {k: float(caps[k]) for k in ("epoch_usd", "day_usd", "month_usd") if k in caps}
        if self.paths.spend.exists():
            now = datetime.now(UTC)
            con = sqlite3.connect(f"file:{self.paths.spend}?mode=ro", uri=True)
            try:
                for scope, key in (("day", now.date().isoformat()), ("month", now.strftime("%Y-%m"))):
                    (total,) = con.execute(f"SELECT COALESCE(SUM(usd), 0) FROM ledger WHERE {scope} = ?",  # noqa: S608
                                           (key,)).fetchone()
                    out[f"{scope}_spent_usd"] = round(float(total), 6)
            except sqlite3.OperationalError:
                pass
            finally:
                con.close()
        return out

    # ------------------------------------------------------------------ lookups

    def work_of(self, hit_id: str) -> str | None:
        g = self._get()
        key = hit_id.split("#", 1)[0]
        if key in g.doc_to_work:
            return g.doc_to_work[key]
        if key.startswith("openalex:") and key[9:] in g.papers.pos:
            return key[9:]
        return key if key in g.papers.pos else None

    def resolve_concept(self, value: str) -> str:
        g = self._get()
        if value in g.concept_info:
            return value
        cid = g.label_key.get(canonical(value))
        if cid is None:
            raise UnknownNode(f"unknown concept {value!r}")
        return cid

    def concepts_in_text(self, text: str, limit: int = 10) -> list[tuple[str, str]]:
        """Concepts whose canonical label or alias appears in ``text`` (longest phrases first)."""
        if not self.built:
            return []
        g = self._get()
        words = canonical(text).split(" ")
        found: dict[str, int] = {}
        for size in range(MAX_NGRAM, 0, -1):
            for i in range(len(words) - size + 1):
                cid = g.label_key.get(canonical(" ".join(words[i:i + size])))
                if cid and cid not in found:
                    found[cid] = size
        ranked = sorted(found, key=lambda cid: (-found[cid], -g.concept_info[cid].n_works, cid))[:limit]
        return [(cid, g.concept_info[cid].label) for cid in ranked]

    def _works(self, ids: list[str], scores: dict[str, float] | None = None, why: str = "") -> list[WorkRef]:
        if not ids:
            return []
        rows = self._rows(f"SELECT {_WORK_COLS} FROM papers p WHERE p.work_id IN (SELECT unnest(?))", [ids])  # noqa: S608
        by_id = {r[0]: r for r in rows}
        return [_work_ref(by_id[i], (scores or {}).get(i, 0.0), why) for i in ids if i in by_id]

    # ------------------------------------------------------------------ retrieval

    def _ppr(self, seeds: dict[int, float]) -> np.ndarray:
        g = self._get()
        return algo.personalized_pagerank(g.walk, seeds)

    def rerank(self, hits: list[Hit], *, weight: float = 0.5) -> list[Hit]:
        """Reorder store hits by (1 - weight) x normalised score + weight x normalised PPR of the hit's work.

        Returns the same Hit objects; hits outside the graph keep their score share and get no PPR boost.
        """
        if not hits or not self.built:
            return list(hits)
        g = self._get()
        top = max((h.score for h in hits), default=0.0) or 1.0
        base = {h.id: max(h.score, 0.0) / top for h in hits}
        work = {h.id: self.work_of(h.id) for h in hits}
        seeds: dict[int, float] = {}
        for h in hits:
            if (w := work[h.id]) is not None:
                seeds[g.papers.pos[w]] = seeds.get(g.papers.pos[w], 0.0) + base[h.id]
        if not seeds:
            return list(hits)
        ppr = self._ppr(seeds)
        raw = {h.id: float(ppr[g.papers.pos[work[h.id]]]) if work[h.id] else 0.0 for h in hits}
        norm = algo.normalise(raw)
        order = {h.id: i for i, h in enumerate(hits)}
        return sorted(hits, key=lambda h: (-((1 - weight) * base[h.id] + weight * norm[h.id]), order[h.id]))

    def expand(self, hits: list[Hit], k: int = 10) -> ExpandResult:
        """Rerank, plus the in-corpus works the walk reaches that the search did not return (follow-up hints)."""
        ranked = self.rerank(hits)
        if not self.built:
            return ExpandResult(hit_ids=[h.id for h in ranked], neighbours=[])
        g = self._get()
        seen = {w for h in hits if (w := self.work_of(h.id))}
        seeds = {g.papers.pos[w]: 1.0 for w in seen}
        if not seeds:
            return ExpandResult(hit_ids=[h.id for h in ranked], neighbours=[])
        ppr = self._ppr(seeds)[: len(g.papers)]
        ppr[~g.in_corpus] = 0.0
        best = [g.papers.ids[i] for i in np.argsort(-ppr, kind="stable") if ppr[i] > 0][: k + len(seen)]
        picked = [w for w in best if w not in seen][:k]
        scores = {w: float(ppr[g.papers.pos[w]]) for w in picked}
        return ExpandResult(hit_ids=[h.id for h in ranked],
                            neighbours=self._works(picked, scores, "citation/concept neighbourhood"))

    def neighbors(self, work_id: str, kind: NeighborKind = "cites", limit: int = 20) -> list[WorkRef]:
        if work_id not in self._get().papers.pos:
            raise UnknownNode(f"unknown work {work_id!r}")
        queries = {
            "cites": "SELECT dst AS w, 1 AS n FROM cites WHERE src = $1",
            "cited_by": "SELECT src AS w, 1 AS n FROM cites WHERE dst = $1",
            "co_cited": "SELECT b.dst AS w, COUNT(*) AS n FROM cites a JOIN cites b ON a.src = b.src "
                        "WHERE a.dst = $1 AND b.dst <> $1 GROUP BY b.dst",
            "coupled": "SELECT b.src AS w, COUNT(*) AS n FROM cites a JOIN cites b ON a.dst = b.dst "
                       "WHERE a.src = $1 AND b.src <> $1 GROUP BY b.src",
            "cluster": "SELECT q.work_id AS w, 1 AS n FROM papers q WHERE q.cluster_id = "
                       "(SELECT cluster_id FROM papers WHERE work_id = $1) AND q.work_id <> $1",
        }
        rows = self._rows(
            f"SELECT {_WORK_COLS}, x.n FROM ({queries[kind]}) x JOIN papers p ON p.work_id = x.w "  # noqa: S608
            "ORDER BY x.n DESC, p.pagerank DESC, p.work_id LIMIT $2", [work_id, limit])
        return [_work_ref(r[:7], r[7], kind) for r in rows]

    # ------------------------------------------------------------------ discovery

    def bridges(self, a: str, c: str, limit: int = 10) -> BridgeResult:
        g = self._get()
        ca, cc = self.resolve_concept(a), self.resolve_concept(c)
        ia, ic = g.concepts.pos[ca], g.concepts.pos[cc]
        direct = bool(g.cooc[ia, ic])
        out: list[Bridge] = []
        for b, score in algo.bridge_nodes(g.cooc, ia, ic)[:limit]:
            cb = g.concepts.ids[b]
            out.append(Bridge(concept=g.concept_info[cb], score=score,
                              works_ab=self._carriers(ca, cb), works_bc=self._carriers(cb, cc)))
        return BridgeResult(a=g.concept_info[ca], c=g.concept_info[cc], direct=direct, bridges=out)

    def _carriers(self, c1: str, c2: str, limit: int = 3) -> list[WorkRef]:
        rows = self._rows(
            f"SELECT {_WORK_COLS} FROM mentions_concept m1 JOIN mentions_concept m2 USING (work_id) "  # noqa: S608
            "JOIN papers p USING (work_id) WHERE m1.concept_id = ? AND m2.concept_id = ? "
            "ORDER BY p.pagerank DESC, p.work_id LIMIT ?", [c1, c2, limit])
        return [_work_ref(r) for r in rows]

    def gaps(self, *, concept: str | None = None, cluster: int | None = None, n: int = 20) -> list[Gap]:
        g = self._get()
        if concept is None and cluster is None:
            rows = self._rows("SELECT c1, c2, score, via FROM predicted_link ORDER BY score DESC, c1, c2 LIMIT ?", [n])
            return [Gap(a=g.concept_info[r[0]], b=g.concept_info[r[1]], score=r[2],
                        via=[g.concept_info[v].label for v in (r[3] or []) if v in g.concept_info]) for r in rows]
        if concept is not None:
            rows_idx = [g.concepts.pos[self.resolve_concept(concept)]]
        else:
            ids = [r[0] for r in self._rows(
                "SELECT m.concept_id FROM in_cluster i JOIN mentions_concept m USING (work_id) WHERE i.cluster_id = ? "
                "GROUP BY m.concept_id ORDER BY COUNT(*) DESC, m.concept_id LIMIT 200", [cluster])]
            rows_idx = [g.concepts.pos[c] for c in ids if c in g.concepts.pos]
        if not rows_idx:
            return []
        out = []
        for i, j, score in algo.gap_scores(g.cooc, rows_idx)[:n]:
            via = [g.concept_info[g.concepts.ids[b]].label for b, _ in algo.bridge_nodes(g.cooc, i, j)[:3]]
            out.append(Gap(a=g.concept_info[g.concepts.ids[i]], b=g.concept_info[g.concepts.ids[j]],
                           score=round(score, 6), via=via))
        return out

    def prior_art_from(self, hits: list[Hit], text: str, k: int = 8) -> list[WorkRef]:
        """Combine vector proximity (the hits) with citation and concept proximity (PPR from hits + concepts)."""
        if not self.built:
            return []
        g = self._get()
        top = max((h.score for h in hits), default=0.0) or 1.0
        vec: dict[str, float] = {}
        for h in hits:
            if (w := self.work_of(h.id)) is not None:
                vec[w] = max(vec.get(w, 0.0), max(h.score, 0.0) / top)
        seeds = {g.papers.pos[w]: s for w, s in vec.items()}
        for cid, _ in self.concepts_in_text(text):
            seeds[len(g.papers) + g.concepts.pos[cid]] = 0.5
        if not seeds:
            return []
        ppr = self._ppr(seeds)[: len(g.papers)]
        ppr[~g.in_corpus] = 0.0
        graph_top = [g.papers.ids[i] for i in np.argsort(-ppr, kind="stable")[:50] if ppr[i] > 0]
        graph = algo.normalise({w: float(ppr[g.papers.pos[w]]) for w in set(graph_top) | set(vec)})
        score = {w: 0.5 * vec.get(w, 0.0) + 0.5 * graph.get(w, 0.0) for w in graph}
        picked = sorted(score, key=lambda w: (-score[w], w))[:k]
        refs = self._works(picked, score)
        for r in refs:
            r.why = "vector + citation" if r.work_id in vec and graph.get(r.work_id, 0) > 0 else \
                ("vector" if r.work_id in vec else "citation/concept neighbourhood")
        return refs

    async def prior_art(self, corpus: str, text: str, k: int = 8) -> list[WorkRef]:
        hits: list[Hit] = []
        if self.store is not None and text.strip():
            resp = await self.store.search(SearchRequest(corpus=corpus, query=text[:2000], k=20,
                                                         filters=SearchFilters(modality=["abstract", "chunk"])))
            hits = resp.hits
        return await asyncio.to_thread(self.prior_art_from, hits, text, k)

    # ------------------------------------------------------------------ memory

    def claim_history(self, *, text: str | None = None, concept: str | None = None, corpus: str | None = None,
                      limit: int = 10) -> list[ClaimView]:
        ids: list[str] = []
        if concept:
            try:
                ids = [self.resolve_concept(concept)]
            except (UnknownNode, GraphNotBuilt):
                ids = []
        elif text:
            ids = [cid for cid, _ in self.concepts_in_text(text)]
        return self.claims.history(concept_ids=ids or None, text=concept if concept and not ids else text,
                                   corpus=corpus, limit=limit)

    def record_epoch(self, record: Any) -> list[str]:
        return self.claims.record_epoch(record, link=self.concepts_in_text if self.built else None)

    # ------------------------------------------------------------------ prompt hints

    def pi_hints(self, corpus: str, phenomenon: str) -> list[str]:
        lines = [f"claim history: {c.line()}" for c in self.claim_history(text=phenomenon, corpus=corpus, limit=5)]
        if self.built:
            for cid, _ in self.concepts_in_text(phenomenon, limit=2):
                for gap in self.gaps(concept=cid, n=3):
                    via = f" via {', '.join(gap.via)}" if gap.via else ""
                    lines.append(f"unexplored pair: {gap.a.label} + {gap.b.label}{via} (score {gap.score:.2f})")
        return lines

    async def validator_hints(self, corpus: str, card: MechanismCard) -> list[str]:
        if card.refused or not card.statement:
            return []
        refs = await self.prior_art(corpus, card.statement)
        return [f"nearest prior work ({r.why}): {r.title or r.work_id} ({r.year or 'n.d.'})"
                + (f" doi:{r.doi}" if r.doi else "") for r in refs[:5]]

    # ------------------------------------------------------------------ dashboard

    def has_corpus(self) -> bool:
        """Builds made before topics have no corpus column; they cannot be filtered by topic."""
        return bool(self._rows("SELECT 1 FROM information_schema.columns WHERE table_name = 'papers' "
                               "AND column_name = 'corpus'"))

    def _corpus_clause(self, corpus: str | None, prefix: str = "") -> tuple[str, list[Any]]:
        if not corpus or not self.has_corpus():
            return "", []
        return f" {prefix}corpus = ?", [corpus]

    def clusters(self, limit: int = 50, corpus: str | None = None) -> list[ClusterView]:
        where, args = self._corpus_clause(corpus, "WHERE ")
        rows = self._rows("SELECT cluster_id, size, label, top_concepts, top_topic FROM clusters"  # noqa: S608
                          f"{where} ORDER BY size DESC, cluster_id LIMIT ?", [*args, limit])
        return [ClusterView(cluster_id=r[0], size=r[1], label=r[2], top_concepts=list(r[3] or []), top_topic=r[4])
                for r in rows]

    def search_nodes(self, q: str, limit: int = 20, corpus: str | None = None) -> list[ViewNode]:
        q = q.strip()
        if not q:
            return []
        g = self._get()
        out: list[ViewNode] = []
        concept_ids = [cid for cid, _ in self.concepts_in_text(q, limit=5)]
        concept_ids += [r[0] for r in self._rows(
            "SELECT concept_id FROM concepts WHERE label ILIKE '%' || $1 || '%' OR list_contains(aliases, $1) "
            "ORDER BY n_works DESC, concept_id LIMIT 5", [q]) if r[0] not in concept_ids]
        out += [ViewNode(id=f"concept:{cid}", type="concept", label=g.concept_info[cid].label,
                         weight=g.concept_info[cid].n_works) for cid in concept_ids[:5]]
        topic = " AND corpus = $3" if corpus and self.has_corpus() else ""
        rows = self._rows(
            "SELECT work_id, title, year, cluster_id, pagerank, doc_id, in_corpus FROM papers "  # noqa: S608
            f"WHERE (work_id = $1 OR doi = lower($1) OR doc_id = $1 OR title ILIKE '%' || $1 || '%'){topic} "
            "ORDER BY in_corpus DESC, pagerank DESC, work_id LIMIT $2", [q, limit, *([corpus] if topic else [])])
        out += [ViewNode(id=f"paper:{r[0]}", type="paper", label=r[1] or r[0], year=r[2], cluster=r[3],
                         weight=r[4] or 0.0, doc_id=r[5], in_corpus=bool(r[6])) for r in rows]
        return out[:limit]

    def neighbourhood(self, node: str, limit: int = 60) -> GraphView:
        kind, _, value = node.partition(":")
        if not value:
            kind, value = "paper", kind
        if kind == "paper":
            return self._paper_view(value, limit)
        if kind == "concept":
            return self._concept_view(self.resolve_concept(value), limit)
        if kind == "cluster" and value.lstrip("-").isdigit():
            return self._cluster_view(int(value), limit)
        raise UnknownNode(f"unknown node {node!r}")

    def _paper_nodes(self, ids: list[str], center: str | None = None) -> list[ViewNode]:
        rows = self._rows("SELECT work_id, title, year, cluster_id, pagerank, doc_id, in_corpus FROM papers "
                          "WHERE work_id IN (SELECT unnest(?))", [ids])
        return [ViewNode(id=f"paper:{r[0]}", type="paper", label=r[1] or r[0], year=r[2], cluster=r[3],
                         weight=r[4] or 0.0, doc_id=r[5], in_corpus=bool(r[6]), center=r[0] == center) for r in rows]

    def _paper_view(self, work_id: str, limit: int) -> GraphView:
        g = self._get()
        if work_id not in g.papers.pos:
            raise UnknownNode(f"unknown work {work_id!r}")
        third = max(1, limit // 3)
        cites = [w.work_id for w in self.neighbors(work_id, "cites", third)]
        cited = [w.work_id for w in self.neighbors(work_id, "cited_by", third)]
        concept_ids = [r[0] for r in self._rows(
            "SELECT concept_id FROM mentions_concept WHERE work_id = ? ORDER BY concept_id", [work_id])]
        nodes = self._paper_nodes([work_id, *cites, *cited], work_id)
        center = next((n for n in nodes if n.center), None)
        nodes += [ViewNode(id=f"concept:{c}", type="concept", label=g.concept_info[c].label,
                           weight=g.concept_info[c].n_works) for c in concept_ids if c in g.concept_info]
        edges = [ViewEdge(source=f"paper:{work_id}", target=f"paper:{w}", kind="cites") for w in cites]
        edges += [ViewEdge(source=f"paper:{w}", target=f"paper:{work_id}", kind="cites") for w in cited]
        edges += [ViewEdge(source=f"paper:{work_id}", target=f"concept:{c}", kind="mentions_concept")
                  for c in concept_ids if c in g.concept_info]
        if center is not None and center.cluster is not None:
            label = self._rows("SELECT label FROM clusters WHERE cluster_id = ?", [center.cluster])
            nodes.append(ViewNode(id=f"cluster:{center.cluster}", type="cluster", cluster=center.cluster,
                                  label=label[0][0] if label else f"cluster {center.cluster}"))
            edges.append(ViewEdge(source=f"paper:{work_id}", target=f"cluster:{center.cluster}", kind="in_cluster"))
        return GraphView(center=f"paper:{work_id}", nodes=nodes, edges=edges)

    def _concept_view(self, cid: str, limit: int) -> GraphView:
        g = self._get()
        half = max(1, limit // 2)
        related = self._rows(
            "SELECT CASE WHEN c1 = $1 THEN c2 ELSE c1 END AS other, SUM(n_works) AS n, "
            "list(DISTINCT rel) FILTER (WHERE rel <> 'cooccurs') FROM concept_related "
            "WHERE c1 = $1 OR c2 = $1 GROUP BY other ORDER BY n DESC, other LIMIT $2", [cid, half])
        papers = [r[0] for r in self._rows(
            "SELECT m.work_id FROM mentions_concept m JOIN papers p USING (work_id) WHERE m.concept_id = ? "
            "ORDER BY p.pagerank DESC, m.work_id LIMIT ?", [cid, limit - len(related)])]
        nodes = [ViewNode(id=f"concept:{cid}", type="concept", label=g.concept_info[cid].label,
                          weight=g.concept_info[cid].n_works, center=True)]
        edges: list[ViewEdge] = []
        for other, _n, rels in related:
            if other not in g.concept_info:
                continue
            nodes.append(ViewNode(id=f"concept:{other}", type="concept", label=g.concept_info[other].label,
                                  weight=g.concept_info[other].n_works))
            edges.append(ViewEdge(source=f"concept:{cid}", target=f"concept:{other}",
                                  kind="concept_related" + (f":{','.join(sorted(rels))}" if rels else "")))
        nodes += self._paper_nodes(papers)
        edges += [ViewEdge(source=f"paper:{w}", target=f"concept:{cid}", kind="mentions_concept") for w in papers]
        return GraphView(center=f"concept:{cid}", nodes=nodes, edges=edges)

    def _cluster_view(self, cluster_id: int, limit: int) -> GraphView:
        g = self._get()
        meta = self._rows("SELECT label, size FROM clusters WHERE cluster_id = ?", [cluster_id])
        if not meta:
            raise UnknownNode(f"unknown cluster {cluster_id}")
        papers = [r[0] for r in self._rows(
            "SELECT work_id FROM papers WHERE cluster_id = ? ORDER BY pagerank DESC, work_id LIMIT ?",
            [cluster_id, limit])]
        nodes = [ViewNode(id=f"cluster:{cluster_id}", type="cluster", label=meta[0][0], cluster=cluster_id,
                          weight=meta[0][1], center=True)]
        nodes += self._paper_nodes(papers)
        edges = [ViewEdge(source=f"paper:{w}", target=f"cluster:{cluster_id}", kind="in_cluster") for w in papers]
        edges += [ViewEdge(source=f"paper:{s}", target=f"paper:{d}", kind="cites") for s, d in self._rows(
            "SELECT src, dst FROM cites WHERE src IN (SELECT unnest($1)) AND dst IN (SELECT unnest($1))", [papers])]
        top = self._rows(
            "SELECT m.concept_id, COUNT(*) AS n FROM in_cluster i JOIN mentions_concept m USING (work_id) "
            "WHERE i.cluster_id = ? GROUP BY m.concept_id ORDER BY n DESC, m.concept_id LIMIT 8", [cluster_id])
        for cid, _ in top:
            if cid in g.concept_info:
                nodes.append(ViewNode(id=f"concept:{cid}", type="concept", label=g.concept_info[cid].label,
                                      weight=g.concept_info[cid].n_works))
                edges.append(ViewEdge(source=f"cluster:{cluster_id}", target=f"concept:{cid}", kind="top_concept"))
        return GraphView(center=f"cluster:{cluster_id}", nodes=nodes, edges=edges)


def open_graph_service(state_dir: Path, store: Store | None = None) -> GraphService:
    return GraphService(GraphPaths(state_dir), store)
