"""Graph storage: one immutable DuckDB file per build, plus a pointer to the current build.

Layout under ``<state_dir>/graph/``::

    builds/<build_id>.duckdb   nodes and edges of one build (written once by ``research-graph build``)
    current                    the build id readers use; replaced atomically after a build finishes
    concepts.duckdb            raw LLM concept extractions, kept across builds (they cost money)
    claims.duckdb              epoch claims, written only by the epoch runner after the gates
    graph-spend.sqlite         the graph's own spend ledger (config/graph-caps.toml)

A build never changes after it is written, so the API reads it with ``read_only=True`` while the next build
is written to a new file. Parquet copies of every table go to the private bucket under ``graph/<build_id>/``.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import duckdb

TABLES = (
    "papers", "authors", "institutions", "concepts", "clusters",
    "cites", "authored_by", "affiliated_with", "mentions_concept", "concept_related", "in_cluster",
    "predicted_link", "build_info",
)

SCHEMA = """
CREATE TABLE papers (
    work_id VARCHAR PRIMARY KEY,   -- OpenAlex W id
    doc_id VARCHAR,                -- registry / Turbopuffer source key, NULL when not indexed
    doi VARCHAR, title VARCHAR, year INTEGER, venue VARCHAR, cited_by INTEGER,
    hop INTEGER, in_corpus BOOLEAN NOT NULL, topic VARCHAR, field VARCHAR,
    cluster_id INTEGER, pagerank DOUBLE,
    corpus VARCHAR                 -- research topic (the ingest job's corpus); NULL for stubs
);
CREATE TABLE authors (author_id VARCHAR PRIMARY KEY, name VARCHAR, orcid VARCHAR);
CREATE TABLE institutions (inst_id VARCHAR PRIMARY KEY, name VARCHAR, ror VARCHAR, country VARCHAR);
CREATE TABLE concepts (
    concept_id VARCHAR PRIMARY KEY, label VARCHAR NOT NULL, type VARCHAR,
    aliases VARCHAR[], n_works INTEGER, first_year INTEGER
);
CREATE TABLE clusters (
    cluster_id INTEGER PRIMARY KEY, size INTEGER, label VARCHAR, top_concepts VARCHAR[], top_topic VARCHAR,
    corpus VARCHAR                 -- the corpus most of the cluster's papers belong to
);
CREATE TABLE cites (src VARCHAR NOT NULL, dst VARCHAR NOT NULL);
CREATE TABLE authored_by (work_id VARCHAR NOT NULL, author_id VARCHAR NOT NULL, position INTEGER);
CREATE TABLE affiliated_with (author_id VARCHAR NOT NULL, inst_id VARCHAR NOT NULL, work_id VARCHAR NOT NULL);
CREATE TABLE mentions_concept (work_id VARCHAR NOT NULL, concept_id VARCHAR NOT NULL, extractor_ver VARCHAR);
-- rel = 'cooccurs' rows are aggregated (work_id NULL); typed rows carry the quoted span from the abstract.
CREATE TABLE concept_related (
    c1 VARCHAR NOT NULL, c2 VARCHAR NOT NULL, rel VARCHAR NOT NULL, n_works INTEGER,
    work_id VARCHAR, quote VARCHAR
);
CREATE TABLE in_cluster (work_id VARCHAR NOT NULL, cluster_id INTEGER NOT NULL);
CREATE TABLE predicted_link (c1 VARCHAR NOT NULL, c2 VARCHAR NOT NULL, score DOUBLE, via VARCHAR[]);
CREATE TABLE build_info (key VARCHAR PRIMARY KEY, value VARCHAR);
"""


def new_build_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


class GraphPaths:
    def __init__(self, state_dir: Path) -> None:
        self.root = state_dir / "graph"
        self.builds = self.root / "builds"

    def build_file(self, build_id: str) -> Path:
        if not build_id or not all(c.isalnum() for c in build_id):
            raise ValueError(f"bad build id {build_id!r}")
        return self.builds / f"{build_id}.duckdb"

    @property
    def pointer(self) -> Path:
        return self.root / "current"

    @property
    def concepts(self) -> Path:
        return self.root / "concepts.duckdb"

    @property
    def claims(self) -> Path:
        return self.root / "claims.duckdb"

    @property
    def spend(self) -> Path:
        return self.root / "graph-spend.sqlite"

    def current(self) -> str | None:
        try:
            build_id = self.pointer.read_text().strip()
        except FileNotFoundError:
            return None
        return build_id if build_id and self.build_file(build_id).exists() else None

    def set_current(self, build_id: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.pointer.with_suffix(".tmp")
        tmp.write_text(build_id)
        os.replace(tmp, self.pointer)


def create_build(path: Path) -> duckdb.DuckDBPyConnection:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"build {path.name} already exists; builds are immutable")
    con = duckdb.connect(str(path))
    con.execute(SCHEMA)
    return con


def open_build(path: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path), read_only=True)
