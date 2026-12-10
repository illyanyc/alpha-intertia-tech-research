"""Graph input: the OpenAlex metadata the bulk ingest already stored, read without new API calls.

The bulk job store (``state/bulk/jobs.sqlite``) keeps one row per OpenAlex work per job in ``papers``:
``openalex_id``, ``hop``, ``state`` (discovered, kept, pruned, stored, wanted, failed, duplicate),
``parent_count`` and ``meta``, the JSON from ``research.bulk.openalex.to_meta`` (``refs``, ``topic``,
``field``, ``venue``, ``authors``, ``abstract``, ...). This module reads that table directly, so the graph
depends on the stored data model and not on the ingest code.

Authors and institutions: when ``meta`` carries ``authorships`` in the OpenAlex shape (``author.id``,
``author.display_name``, ``author.orcid``, ``institutions[].id/display_name/ror/country_code``), they are
used as is. Otherwise authors come from the ``authors`` name list with name-derived ids and no institution.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

# States whose works are in the store (Turbopuffer abstract row, and chunks when full text was legitimate).
INDEXED_STATES = ("stored", "wanted")
# States the ingest kept; they belong to the corpus even before their window is fetched.
CORPUS_STATES = ("kept", *INDEXED_STATES)
_STATE_RANK = {s: i for i, s in enumerate(("stored", "wanted", "kept", "duplicate", "failed", "discovered", "pruned"))}


class Institution(BaseModel):
    inst_id: str
    name: str = ""
    ror: str | None = None
    country: str | None = None


class Authorship(BaseModel):
    author_id: str
    name: str = ""
    orcid: str | None = None
    position: int = 0
    institutions: list[Institution] = Field(default_factory=list)


class Work(BaseModel):
    work_id: str
    doc_id: str | None = None
    doi: str | None = None
    title: str = ""
    year: int | None = None
    venue: str | None = None
    cited_by: int = 0
    hop: int | None = None
    in_corpus: bool = False
    corpus: str | None = None  # the ingest job's corpus (research topic)
    topic: str | None = None
    field: str | None = None
    refs: list[str] = Field(default_factory=list)
    abstract: str = ""
    authorships: list[Authorship] = Field(default_factory=list)


class WorkSource(Protocol):
    def works(self) -> Iterable[Work]: ...


def short_id(value: str | None) -> str | None:
    if not value:
        return None
    return value.rstrip("/").rsplit("/", 1)[-1]


def name_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return f"name:{slug}" if slug else ""


def _authorships(meta: dict[str, Any]) -> list[Authorship]:
    out: list[Authorship] = []
    rich = meta.get("authorships")
    if isinstance(rich, list) and rich:
        for pos, a in enumerate(rich):
            author = a.get("author") or {}
            name = author.get("display_name") or a.get("raw_author_name") or ""
            aid = short_id(author.get("id")) or name_id(name)
            if not aid:
                continue
            insts = [
                Institution(inst_id=iid, name=i.get("display_name") or "", ror=short_id(i.get("ror")),
                            country=i.get("country_code"))
                for i in (a.get("institutions") or []) if (iid := short_id(i.get("id")))
            ]
            out.append(Authorship(author_id=aid, name=name, orcid=short_id(author.get("orcid")), position=pos,
                                  institutions=insts))
        return out
    for pos, name in enumerate(meta.get("authors") or []):
        if aid := name_id(str(name)):
            out.append(Authorship(author_id=aid, name=str(name), position=pos))
    return out


def work_from_meta(meta: dict[str, Any], *, hop: int | None, state: str, corpus: str | None = None) -> Work | None:
    work_id = short_id(meta.get("openalex_id") or meta.get("id"))
    if not work_id:
        return None
    return Work(
        work_id=work_id,
        doc_id=f"openalex:{work_id}" if state in INDEXED_STATES else None,
        doi=meta.get("doi"), title=meta.get("title") or "", year=meta.get("year"), venue=meta.get("venue"),
        cited_by=int(meta.get("cited_by") or 0), hop=hop, in_corpus=state in CORPUS_STATES, corpus=corpus,
        topic=meta.get("topic"), field=meta.get("field"),
        refs=[r for r in (short_id(x) for x in meta.get("refs") or []) if r],
        abstract=meta.get("abstract") or "", authorships=_authorships(meta),
    )


class JobStoreSource:
    """Every paper row in the bulk job store; one Work per OpenAlex id (best state, lowest hop)."""

    def __init__(self, path: Path, job_ids: list[str] | None = None) -> None:
        self.path = path
        self.job_ids = job_ids

    def _rows(self) -> Iterator[sqlite3.Row]:
        con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            has_jobs = con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'jobs'").fetchone()
            sql = ("SELECT p.openalex_id, p.hop, p.state, p.meta, j.corpus FROM papers p "
                   "LEFT JOIN jobs j ON j.job_id = p.job_id" if has_jobs else
                   "SELECT openalex_id, hop, state, meta, NULL AS corpus FROM papers p")
            args: list[str] = []
            if self.job_ids:
                sql += f" WHERE p.job_id IN ({', '.join('?' for _ in self.job_ids)})"
                args = list(self.job_ids)
            yield from con.execute(sql, args)
        finally:
            con.close()

    def fingerprint(self) -> str:
        """Changes whenever the ingest or the crawl adds or re-states a corpus paper (no metadata read)."""
        con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            states = ", ".join("?" for _ in CORPUS_STATES)
            sql = f"SELECT COUNT(*), MAX(updated_at) FROM papers WHERE state IN ({states})"  # noqa: S608
            args: list[str] = list(CORPUS_STATES)
            if self.job_ids:
                sql += f" AND job_id IN ({', '.join('?' for _ in self.job_ids)})"
                args += self.job_ids
            count, latest = con.execute(sql, args).fetchone()
        finally:
            con.close()
        return f"{count}:{latest or ''}"

    def works(self) -> list[Work]:
        best: dict[str, tuple[int, int, Work]] = {}
        for row in self._rows():
            if not row["meta"]:
                continue
            work = work_from_meta(json.loads(row["meta"]), hop=row["hop"], state=row["state"], corpus=row["corpus"])
            if work is None:
                continue
            rank = (_STATE_RANK.get(row["state"], 99), row["hop"] if row["hop"] is not None else 99)
            if work.work_id not in best or rank < best[work.work_id][:2]:
                best[work.work_id] = (*rank, work)
        return [w for _, _, w in best.values()]


class MetaListSource:
    """In-memory source: (meta, hop, state) triples. Used by tests and one-off builds."""

    def __init__(self, items: Iterable[tuple[dict[str, Any], int | None, str]]) -> None:
        self.items = list(items)

    def works(self) -> list[Work]:
        out = [work_from_meta(m, hop=h, state=s) for m, h, s in self.items]
        return [w for w in out if w is not None]
