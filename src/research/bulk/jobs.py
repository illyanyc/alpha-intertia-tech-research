"""Resumable bulk-ingest jobs: one SQLite file, a job table and a per-paper state machine.

Paper states: discovered -> kept | pruned -> stored | wanted | failed (| duplicate). Every step is keyed by
the OpenAlex id and is idempotent, so a crashed or paused job continues where it stopped. Dedupe: the
OpenAlex id is the primary key per job; DOIs already in the document registry are marked duplicate; raw
bytes are content-addressed in the raw store.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import tomllib
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from research.models import CoreProgress

JobStatus = Literal["queued", "running", "paused", "done", "failed", "capped"]
CapPeriod = Literal["total", "day"]
ET = ZoneInfo("America/New_York")
PAPER_STATES = ("discovered", "kept", "pruned", "stored", "wanted", "failed", "duplicate", "abstract")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY, name TEXT, corpus TEXT, status TEXT, phase TEXT, params TEXT,
    started_at TEXT, updated_at TEXT, last_error TEXT,
    modal_usd REAL DEFAULT 0, turbopuffer_usd REAL DEFAULT 0, openalex_usd REAL DEFAULT 0, cap_usd REAL
);
CREATE TABLE IF NOT EXISTS papers (
    job_id TEXT NOT NULL, openalex_id TEXT NOT NULL, hop INTEGER NOT NULL, state TEXT NOT NULL,
    doi TEXT, parent_count INTEGER DEFAULT 0, meta TEXT, error TEXT, rows INTEGER DEFAULT 0,
    fetched INTEGER DEFAULT 0, updated_at TEXT,
    PRIMARY KEY (job_id, openalex_id)
);
CREATE INDEX IF NOT EXISTS papers_state ON papers (job_id, hop, state);
CREATE TABLE IF NOT EXISTS job_spend_days (
    job_id TEXT NOT NULL, day TEXT NOT NULL,
    modal_usd REAL DEFAULT 0, turbopuffer_usd REAL DEFAULT 0, openalex_usd REAL DEFAULT 0,
    PRIMARY KEY (job_id, day)
);
"""


INGEST_CONFIG = Path(__file__).resolve().parents[3] / "config" / "ingest.toml"


def default_cap_period(path: Path = INGEST_CONFIG) -> CapPeriod:
    """``[caps] job_period`` in config/ingest.toml: how a job's cap_usd is read when the job sets none."""
    period = tomllib.loads(path.read_text()).get("caps", {}).get("job_period", "total") if path.exists() else "total"
    return "day" if period == "day" else "total"


def et_today() -> date:
    """The ingest caps' day: midnight to midnight in America/New_York, like the epoch caps."""
    return datetime.now(ET).date()


def now() -> str:
    return datetime.now(UTC).isoformat()


class HopCounts(BaseModel):
    discovered: int = 0
    kept: int = 0
    pruned: int = 0
    fetched: int = 0
    wanted: int = 0
    embedded: int = 0
    stored: int = 0
    failed: int = 0
    duplicate: int = 0
    abstract: int = 0  # pruned papers indexed on the abstract-only tier


class JobSpend(BaseModel):
    modal_usd: float = 0.0
    turbopuffer_usd: float = 0.0
    openalex_usd: float = 0.0
    total_usd: float = 0.0
    cap_usd: float = 0.0
    cap_period: CapPeriod = "total"  # "day": cap_usd is a budget per ET day; "total": over the job's life
    today_usd: float = 0.0  # spent on the current ET day
    day: str | None = None  # that ET day


class JobSummary(BaseModel):
    job_id: str
    name: str
    corpus: str
    status: JobStatus
    phase: str
    counts: dict[str, HopCounts] = Field(default_factory=dict)
    spend: JobSpend = Field(default_factory=JobSpend)
    params: dict[str, Any] = Field(default_factory=dict)
    started_at: str | None = None
    updated_at: str | None = None
    last_error: str | None = None


class JobStore:
    def __init__(self, path: Path, *, default_period: CapPeriod = "total",
                 today: Callable[[], date] = et_today) -> None:
        """``default_period`` applies to jobs without their own cap period (config/ingest.toml [caps])."""
        self.default_period: CapPeriod = default_period
        self.today = today
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)
            columns = {r[1] for r in self._db.execute("PRAGMA table_info(jobs)")}
            if "cap_period" not in columns:
                self._db.execute("ALTER TABLE jobs ADD COLUMN cap_period TEXT")
            self._db.commit()

    def close(self) -> None:
        self._db.close()

    def _exec(self, sql: str, args: tuple | list = ()) -> list[sqlite3.Row]:
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
            self._db.commit()
        return rows

    # ------------------------------------------------------------------ jobs

    def create(self, name: str, corpus: str, params: dict[str, Any], cap_usd: float) -> str:
        job_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
        self._exec("INSERT INTO jobs (job_id, name, corpus, status, phase, params, started_at, updated_at, cap_usd) "
                   "VALUES (?, ?, ?, 'queued', 'core', ?, ?, ?, ?)",
                   (job_id, name, corpus, json.dumps(params), now(), now(), cap_usd))
        return job_id

    def set(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        sets = ", ".join(f"{k} = ?" for k in fields)
        self._exec(f"UPDATE jobs SET {sets}, updated_at = ? WHERE job_id = ?",  # noqa: S608
                   [*fields.values(), now(), job_id])

    def add_spend(self, job_id: str, *, modal: float = 0.0, turbopuffer: float = 0.0, openalex: float = 0.0) -> None:
        day = self.today().isoformat()
        with self._lock:
            self._db.execute("UPDATE jobs SET modal_usd = modal_usd + ?, turbopuffer_usd = turbopuffer_usd + ?, "
                             "openalex_usd = openalex_usd + ?, updated_at = ? WHERE job_id = ?",
                             (modal, turbopuffer, openalex, now(), job_id))
            self._db.execute("INSERT INTO job_spend_days (job_id, day, modal_usd, turbopuffer_usd, openalex_usd) "
                             "VALUES (?, ?, ?, ?, ?) ON CONFLICT (job_id, day) DO UPDATE SET "
                             "modal_usd = modal_usd + excluded.modal_usd, "
                             "turbopuffer_usd = turbopuffer_usd + excluded.turbopuffer_usd, "
                             "openalex_usd = openalex_usd + excluded.openalex_usd",
                             (job_id, day, modal, turbopuffer, openalex))
            self._db.commit()

    def spent_on(self, job_id: str, day: date) -> float:
        rows = self._exec("SELECT modal_usd + turbopuffer_usd + openalex_usd AS usd FROM job_spend_days "
                          "WHERE job_id = ? AND day = ?", (job_id, day.isoformat()))
        return float(rows[0]["usd"]) if rows else 0.0

    def status(self, job_id: str) -> str | None:
        rows = self._exec("SELECT status FROM jobs WHERE job_id = ?", (job_id,))
        return rows[0]["status"] if rows else None

    def summary(self, job_id: str) -> JobSummary | None:
        rows = self._exec("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        if not rows:
            return None
        j = dict(rows[0])
        counts: dict[str, HopCounts] = {}
        for r in self._exec("SELECT hop, state, COUNT(*) AS n, SUM(fetched) AS f, "
                            "SUM(CASE WHEN rows > 0 THEN 1 ELSE 0 END) AS e "
                            "FROM papers WHERE job_id = ? GROUP BY hop, state", (job_id,)):
            c = counts.setdefault(str(r["hop"]), HopCounts())
            c.discovered += r["n"]
            if r["state"] in ("kept", "stored", "wanted", "failed", "duplicate"):
                c.kept += r["n"]
            if r["state"] in PAPER_STATES and r["state"] not in ("discovered", "kept"):
                setattr(c, r["state"], getattr(c, r["state"]) + r["n"])
            c.fetched += r["f"] or 0
            c.embedded += r["e"] or 0
        total = (j["modal_usd"] or 0) + (j["turbopuffer_usd"] or 0) + (j["openalex_usd"] or 0)
        day = self.today()
        return JobSummary(
            job_id=j["job_id"], name=j["name"], corpus=j["corpus"], status=j["status"], phase=j["phase"],
            counts=counts, params=json.loads(j["params"] or "{}"),
            spend=JobSpend(modal_usd=round(j["modal_usd"] or 0, 4), turbopuffer_usd=round(j["turbopuffer_usd"] or 0, 4),
                           openalex_usd=round(j["openalex_usd"] or 0, 4), total_usd=round(total, 4),
                           cap_usd=j["cap_usd"] or 0, cap_period=j["cap_period"] or self.default_period,
                           today_usd=round(self.spent_on(job_id, day), 4), day=day.isoformat()),
            started_at=j["started_at"], updated_at=j["updated_at"], last_error=j["last_error"],
        )

    def list_jobs(self, limit: int = 50) -> list[JobSummary]:
        ids = [r["job_id"] for r in self._exec("SELECT job_id FROM jobs ORDER BY started_at DESC LIMIT ?", (limit,))]
        return [s for s in (self.summary(i) for i in ids) if s]

    # ------------------------------------------------------------------ papers

    def add_papers(self, job_id: str, hop: int, items: list[tuple[str, dict[str, Any], int]]) -> int:
        """(openalex_id, meta, parent_count). Existing ids keep their state; parent counts are maxed."""
        with self._lock:
            before = self._db.total_changes
            self._db.executemany(
                "INSERT INTO papers (job_id, openalex_id, hop, state, doi, parent_count, meta, updated_at) "
                "VALUES (?, ?, ?, 'discovered', ?, ?, ?, ?) ON CONFLICT (job_id, openalex_id) DO UPDATE SET "
                "parent_count = MAX(parent_count, excluded.parent_count)",
                [(job_id, oid, hop, (m.get("doi") or None), pc, json.dumps(m), now()) for oid, m, pc in items])
            self._db.commit()
            return self._db.total_changes - before

    def has(self, job_id: str, openalex_id: str) -> bool:
        return bool(self._exec("SELECT 1 FROM papers WHERE job_id = ? AND openalex_id = ?", (job_id, openalex_id)))

    def known_ids(self, job_id: str) -> set[str]:
        return {r[0] for r in self._exec("SELECT openalex_id FROM papers WHERE job_id = ?", (job_id,))}

    def papers(self, job_id: str, *, hop: int | None = None, states: tuple[str, ...] = (), limit: int = 1000
               ) -> list[dict[str, Any]]:
        where, args = ["job_id = ?"], [job_id]
        if hop is not None:
            where.append("hop = ?")
            args.append(hop)
        if states:
            where.append(f"state IN ({', '.join('?' for _ in states)})")
            args += list(states)
        # Lower hops first, so the core is fully indexed before the much larger hop 1.
        rows = self._exec(f"SELECT * FROM papers WHERE {' AND '.join(where)} ORDER BY hop, openalex_id LIMIT ?",  # noqa: S608
                          [*args, limit])
        return [{**dict(r), "meta": json.loads(r["meta"] or "{}")} for r in rows]

    def stale_wanted(self, job_id: str, note: str, limit: int = 1000) -> list[dict[str, Any]]:
        """Wanted papers whose error is not ``note``: tried by an older fetcher revision, so worth retrying."""
        rows = self._exec("SELECT * FROM papers WHERE job_id = ? AND state = 'wanted' AND COALESCE(error, '') != ? "
                          "ORDER BY openalex_id LIMIT ?", (job_id, note, limit))
        return [{**dict(r), "meta": json.loads(r["meta"] or "{}")} for r in rows]

    def mark(self, job_id: str, openalex_id: str, state: str, **fields: Any) -> None:
        assert state in PAPER_STATES, state
        extra = "".join(f", {k} = ?" for k in fields)
        self._exec(f"UPDATE papers SET state = ?{extra}, updated_at = ? WHERE job_id = ? AND openalex_id = ?",  # noqa: S608
                   [state, *fields.values(), now(), job_id, openalex_id])

    def update_meta(self, job_id: str, openalex_id: str, meta: dict[str, Any]) -> None:
        self._exec("UPDATE papers SET meta = ?, doi = ?, updated_at = ? WHERE job_id = ? AND openalex_id = ?",
                   (json.dumps(meta), meta.get("doi"), now(), job_id, openalex_id))


# Core papers in these states still wait for the crawl; every other state (stored, wanted, failed, duplicate,
# pruned) has been processed.
CORE_PENDING_STATES = ("discovered", "kept")


def core_progress(db: Path, corpus: str) -> CoreProgress | None:
    """The corpus's core (hop 0) crawl progress across its jobs, read-only; None when it has no crawl."""
    if not db.exists():
        return None
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT p.state, COUNT(DISTINCT p.openalex_id) FROM papers p JOIN jobs j "
                           "ON j.job_id = p.job_id WHERE j.corpus = ? AND p.hop = 0 GROUP BY p.state",
                           (corpus,)).fetchall()
    except sqlite3.OperationalError:
        return None
    finally:
        con.close()
    total = sum(n for _, n in rows)
    if not total:
        return None
    return CoreProgress(corpus=corpus, done=sum(n for st, n in rows if st not in CORE_PENDING_STATES), total=total)
