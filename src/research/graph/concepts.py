"""Concept extraction from abstracts only, on the undergrad tier, under the graph's own spend cap.

Each abstract gets one call with a closed schema: at most 10 concepts of six types and at most 5 typed
relations. A relation is kept only if both ends are among the concepts and its quote appears verbatim in the
abstract; anything else is dropped, not repaired, so a bad relation never costs a second call.

Extractions are an ingest cost, charged to ``config/graph-caps.toml`` through a separate ``SpendLedger``
(``state/graph/graph-spend.sqlite``), never to the epoch caps. One extraction run is one ledger "epoch"
(``graph:<run_id>``) capped at ``epoch_usd``; the run stops cleanly when the next call would pass a cap.
Raw output is kept in ``concepts.duckdb`` across builds, keyed by work and ``extractor_ver``. Before the
corpus passes ``spot_check_over`` extractions, ``research.graph.audit`` spot-checks a sample with a model from
another family; a failed audit quarantines that model's extractions (status ``rejected``).
"""

from __future__ import annotations

import asyncio
import hashlib
import random
import re
import tomllib
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import duckdb
from pydantic import BaseModel, Field

from research.graph.source import Work
from research.models_client import JSONRepairFailed, ModelClient
from research.spend import CONFIG_DIR, SpendError, SpendLedger

ROLE = "graph_concepts"
EXTRACTOR_VER = "abstract-v1"
ConceptType = Literal["phenomenon", "mechanism", "method", "device/material", "quantity", "model/theory"]
RelationType = Literal["causes", "enables", "measures", "limits", "contradicts", "part_of", "uses"]

SYSTEM = """You extract concepts from one scientific abstract for a citation-and-concept graph.

Rules:
- Use only the abstract. Do not add background knowledge.
- At most 10 concepts. A concept is a short noun phrase as written in the abstract (2 to 6 words is typical),
  with one type: phenomenon, mechanism, method, device/material, quantity, model/theory.
- Prefer specific technical concepts ("inter-area oscillation", "grid-forming inverter") over generic words
  ("system", "method", "results").
- At most 5 relations between your concepts. Each relation must quote the exact span of the abstract that
  states it, copied character for character. If no span states a relation, return no relation.
- Return only JSON."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS extractions (
    work_id VARCHAR NOT NULL, extractor_ver VARCHAR NOT NULL, model VARCHAR, status VARCHAR NOT NULL,
    detail VARCHAR, run_id VARCHAR, created_at VARCHAR, PRIMARY KEY (work_id, extractor_ver)
);
CREATE TABLE IF NOT EXISTS raw_concepts (
    work_id VARCHAR NOT NULL, label VARCHAR NOT NULL, type VARCHAR, extractor_ver VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS raw_relations (
    work_id VARCHAR NOT NULL, a VARCHAR NOT NULL, b VARCHAR NOT NULL, rel VARCHAR NOT NULL, quote VARCHAR,
    extractor_ver VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS audits (
    run_id VARCHAR NOT NULL, extractor_ver VARCHAR NOT NULL, extractor_model VARCHAR NOT NULL,
    auditor_model VARCHAR NOT NULL, sample INTEGER, items INTEGER, correct INTEGER, precision DOUBLE,
    passed BOOLEAN NOT NULL, created_at VARCHAR NOT NULL
);
"""


class ConceptItem(BaseModel):
    label: str = Field(min_length=2, max_length=100)
    type: ConceptType


class ConceptRelation(BaseModel):
    a: str = Field(min_length=2, max_length=100)
    b: str = Field(min_length=2, max_length=100)
    rel: RelationType
    quote: str = Field(min_length=3, max_length=400)


class AbstractConcepts(BaseModel):
    concepts: list[ConceptItem] = Field(default_factory=list, max_length=10)
    relations: list[ConceptRelation] = Field(default_factory=list, max_length=5)


class ExtractionSettings(BaseModel):
    concurrency: int = 8
    max_abstract_chars: int = 4000
    min_abstract_chars: int = 200
    # Before extractions pass this many, a model from another family audits a random sample against the
    # verbatim-quote rule; extraction continues only at or above the precision floor.
    spot_check_over: int = 10_000
    spot_check_sample: int = 200
    spot_check_min_precision: float = 0.9


class ExtractionReport(BaseModel):
    run_id: str
    candidates: int
    attempted: int = 0
    extracted: int = 0
    failed: int = 0
    spend_usd: float = 0.0
    stopped: str | None = None


def load_settings(path: Path = CONFIG_DIR / "graph-caps.toml") -> ExtractionSettings:
    return ExtractionSettings.model_validate(tomllib.loads(path.read_text()).get("extraction", {}))


_GENERIC = {"system", "systems", "method", "methods", "result", "results", "approach", "paper", "study", "model",
            "analysis", "data", "performance"}


def canonical(label: str) -> str:
    """Lowercase, collapse whitespace and punctuation, singularise a plain trailing 's' on the last word."""
    text = re.sub(r"[^\w\s\-/+]", " ", label.lower()).replace("_", " ")
    words = re.sub(r"\s+", " ", text).strip(" -/").split(" ")
    if words and len(words[-1]) > 3 and words[-1].endswith("s") and not words[-1].endswith(("ss", "us", "is")):
        words[-1] = words[-1][:-1]
    return " ".join(w for w in words if w)


def concept_id(key: str) -> str:
    return "c" + hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:12]


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def clean(result: AbstractConcepts, abstract: str) -> AbstractConcepts:
    """Drop generic or duplicate concepts and every relation without a verbatim quote or known endpoints."""
    seen: set[str] = set()
    concepts: list[ConceptItem] = []
    for c in result.concepts:
        key = canonical(c.label)
        if not key or key in _GENERIC or key in seen:
            continue
        seen.add(key)
        concepts.append(c)
    body = _squash(abstract)
    relations = [
        r for r in result.relations
        if canonical(r.a) in seen and canonical(r.b) in seen and canonical(r.a) != canonical(r.b)
        and _squash(r.quote) in body
    ]
    return AbstractConcepts(concepts=concepts, relations=relations)


class ConceptStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._con = duckdb.connect(str(path))
        self._con.execute(_SCHEMA)
        self._lock = asyncio.Lock()

    def close(self) -> None:
        self._con.close()

    def done(self, extractor_ver: str = EXTRACTOR_VER) -> set[str]:
        rows = self._con.execute("SELECT work_id FROM extractions WHERE extractor_ver = ? AND status = 'ok'",
                                 [extractor_ver]).fetchall()
        return {r[0] for r in rows}

    async def save(self, work_id: str, result: AbstractConcepts | None, *, model: str, run_id: str,
                   status: str = "ok", detail: str = "", extractor_ver: str = EXTRACTOR_VER) -> None:
        async with self._lock:
            con = self._con
            con.execute("BEGIN")
            con.execute("DELETE FROM raw_concepts WHERE work_id = ? AND extractor_ver = ?", [work_id, extractor_ver])
            con.execute("DELETE FROM raw_relations WHERE work_id = ? AND extractor_ver = ?", [work_id, extractor_ver])
            if result is not None:
                if result.concepts:
                    con.executemany("INSERT INTO raw_concepts VALUES (?, ?, ?, ?)",
                                    [[work_id, c.label, c.type, extractor_ver] for c in result.concepts])
                if result.relations:
                    con.executemany("INSERT INTO raw_relations VALUES (?, ?, ?, ?, ?, ?)",
                                    [[work_id, r.a, r.b, r.rel, r.quote, extractor_ver] for r in result.relations])
            con.execute("INSERT OR REPLACE INTO extractions VALUES (?, ?, ?, ?, ?, ?, ?)",
                        [work_id, extractor_ver, model, status, detail[:500], run_id, datetime.now(UTC).isoformat()])
            con.execute("COMMIT")

    def concepts(self) -> list[tuple[str, str, str | None, str]]:
        """(work_id, label, type, extractor_ver) for every successful extraction."""
        return self._con.execute(
            "SELECT c.work_id, c.label, c.type, c.extractor_ver FROM raw_concepts c JOIN extractions e "
            "ON e.work_id = c.work_id AND e.extractor_ver = c.extractor_ver AND e.status = 'ok'").fetchall()

    def relations(self) -> list[tuple[str, str, str, str, str]]:
        """(work_id, a, b, rel, quote) for every successful extraction."""
        return self._con.execute(
            "SELECT r.work_id, r.a, r.b, r.rel, r.quote FROM raw_relations r JOIN extractions e "
            "ON e.work_id = r.work_id AND e.extractor_ver = r.extractor_ver AND e.status = 'ok'").fetchall()

    def counts(self) -> dict[str, int]:
        rows = self._con.execute("SELECT status, COUNT(*) FROM extractions GROUP BY status").fetchall()
        return {r[0]: int(r[1]) for r in rows}

    def ok_ids(self, model: str, extractor_ver: str = EXTRACTOR_VER) -> list[str]:
        rows = self._con.execute("SELECT work_id FROM extractions WHERE extractor_ver = ? AND model = ? AND "
                                 "status = 'ok' ORDER BY work_id", [extractor_ver, model]).fetchall()
        return [r[0] for r in rows]

    def extraction(self, work_id: str, extractor_ver: str = EXTRACTOR_VER) -> AbstractConcepts:
        concepts = self._con.execute("SELECT label, type FROM raw_concepts WHERE work_id = ? AND extractor_ver = ?",
                                     [work_id, extractor_ver]).fetchall()
        relations = self._con.execute(
            "SELECT a, b, rel, quote FROM raw_relations WHERE work_id = ? AND extractor_ver = ?",
            [work_id, extractor_ver]).fetchall()
        return AbstractConcepts.model_construct(
            concepts=[ConceptItem.model_construct(label=lab, type=t) for lab, t in concepts],
            relations=[ConceptRelation.model_construct(a=a, b=b, rel=r, quote=q) for a, b, r, q in relations])

    def save_audit(self, row: dict) -> None:
        self._con.execute(
            "INSERT INTO audits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [row["run_id"], row.get("extractor_ver", EXTRACTOR_VER), row["extractor_model"], row["auditor_model"],
             row["sample"], row["items"], row["correct"], row["precision"], row["passed"],
             datetime.now(UTC).isoformat()])

    def latest_audit(self, model: str, extractor_ver: str = EXTRACTOR_VER) -> dict | None:
        row = self._con.execute(
            "SELECT run_id, auditor_model, sample, items, correct, precision, passed, created_at FROM audits "
            "WHERE extractor_ver = ? AND extractor_model = ? ORDER BY created_at DESC LIMIT 1",
            [extractor_ver, model]).fetchone()
        if row is None:
            return None
        keys = ("run_id", "auditor_model", "sample", "items", "correct", "precision", "passed", "created_at")
        return dict(zip(keys, row, strict=True))

    def quarantine(self, model: str, extractor_ver: str = EXTRACTOR_VER) -> int:
        """A failed spot-check: builds stop using every extraction this model made."""
        n = len(self.ok_ids(model, extractor_ver))
        self._con.execute("UPDATE extractions SET status = 'rejected', detail = 'failed spot-check' "
                          "WHERE extractor_ver = ? AND model = ? AND status = 'ok'", [extractor_ver, model])
        return n


def candidates(works: Sequence[Work], store: ConceptStore, cfg: ExtractionSettings) -> list[Work]:
    """In-corpus works with a usable abstract and no extraction yet, core first, then by citations."""
    done = store.done()
    todo = [w for w in works if w.in_corpus and len(w.abstract) >= cfg.min_abstract_chars and w.work_id not in done]
    todo.sort(key=lambda w: (w.hop if w.hop is not None else 99, -w.cited_by, w.work_id))
    return todo


def user_prompt(work: Work, max_chars: int) -> str:
    return f"Title: {work.title}\n\nAbstract:\n{work.abstract[:max_chars]}"


async def extract(
    works: Sequence[Work],
    store: ConceptStore,
    models: ModelClient,
    *,
    run_id: str,
    settings: ExtractionSettings | None = None,
    limit: int | None = None,
    sample_seed: str | None = None,
) -> ExtractionReport:
    """Extract concepts for in-corpus works with an abstract and no extraction yet, until the cap stops it.

    Spot-checking is the caller's job (``research.graph.audit.extract_checked``). ``sample_seed`` picks the
    works at random instead of core-first, for an audit sample."""
    cfg = settings or ExtractionSettings()
    ledger: SpendLedger = models.ledger
    todo = candidates(works, store, cfg)
    if sample_seed is not None:
        random.Random(sample_seed).shuffle(todo)  # noqa: S311 - sampling, not security
    if limit is not None:
        todo = todo[:max(0, limit)]
    report = ExtractionReport(run_id=run_id, candidates=len(todo))
    epoch_id = f"graph:{run_id}"
    model = models.routing.agents[ROLE].model
    queue: asyncio.Queue[Work] = asyncio.Queue()
    for w in todo:
        queue.put_nowait(w)
    stop = asyncio.Event()

    async def worker() -> None:
        while not stop.is_set():
            try:
                work = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            report.attempted += 1
            try:
                result = await models.complete_json(epoch_id, ROLE, SYSTEM, user_prompt(work, cfg.max_abstract_chars),
                                                    AbstractConcepts)
            except SpendError as exc:
                report.attempted -= 1
                report.stopped = f"spend cap: {exc}"
                stop.set()
                return
            except (JSONRepairFailed, ValueError) as exc:
                report.failed += 1
                await store.save(work.work_id, None, model=model, run_id=run_id, status="failed", detail=str(exc))
                continue
            await store.save(work.work_id, clean(result, work.abstract), model=model, run_id=run_id)
            report.extracted += 1

    await asyncio.gather(*(worker() for _ in range(max(1, cfg.concurrency))))
    report.spend_usd = round((await ledger.budget(epoch_id)).epoch_usd_spent, 6)
    return report


def canonical_concepts(rows: Sequence[tuple[str, str, str | None, str]]) -> tuple[
        dict[str, dict], list[tuple[str, str, str]]]:
    """Merge raw labels into concepts. Returns ({concept_id: info}, [(work_id, concept_id, extractor_ver)])."""
    labels: dict[str, Counter] = {}
    types: dict[str, Counter] = {}
    mentions: set[tuple[str, str, str]] = set()
    for work_id, label, ctype, ver in rows:
        key = canonical(label)
        if not key or key in _GENERIC:
            continue
        cid = concept_id(key)
        labels.setdefault(cid, Counter())[label.strip()] += 1
        types.setdefault(cid, Counter())[ctype or ""] += 1
        mentions.add((work_id, cid, ver))
    info = {
        cid: {"label": c.most_common(1)[0][0], "type": types[cid].most_common(1)[0][0] or None,
              "aliases": sorted(set(c) - {c.most_common(1)[0][0]})[:20]}
        for cid, c in labels.items()
    }
    return info, sorted(mentions)
