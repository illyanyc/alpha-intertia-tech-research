"""The scheduled graph job. ``POST /graph/jobs`` starts it, from the dashboard or ``research-scheduler``.

Where ``research-graph@.service`` is installed (the agent droplet) each job runs as its own unit,
``research-graph@<job id>.service``, which loads the model keys and bucket credentials itself, so an API
restart (every deploy) does not kill a build; polkit lets the ``research`` user start only those instances.
The API writes the request to ``graph/requests/<job id>.json`` and the running job to ``graph/running.json``;
the unit writes the result. Elsewhere (the home machine) the job runs inside the API process.

The scheduler triggers it wherever it runs (home machine or DigitalOcean):

* nightly, ``concepts=True``: incremental concept extraction behind the automated spot-check, then a rebuild
  and a Parquet backup to the bucket if anything changed;
* every ``graph_crawl_check_minutes``, ``concepts=False``: a rebuild and backup only when the crawl added or
  re-stated papers since the current build (free: no model calls).

Change is detected by the job store's fingerprint (corpus paper count and latest update), stored in each
build's ``build_info``. One job runs at a time; a trigger while one runs returns the running job. The last
result is kept in ``state/graph/jobs.json`` for the dashboard and the scheduler's digest.
"""

from __future__ import annotations

import asyncio
import logging
import re
import subprocess  # noqa: S404 - fixed systemctl argv, the unit name is validated
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from research.bulk.rawstore import RawStore
from research.graph.audit import CheckedReport, extract_checked
from research.graph.backup import backup_build
from research.graph.build import BuildSummary, build_from_paths
from research.graph.concepts import ConceptStore, ExtractionSettings, load_settings
from research.graph.source import JobStoreSource
from research.graph.store import GraphPaths, new_build_id, open_build
from research.models_client import ModelClient

log = logging.getLogger("research.graph.nightly")
ModelsFactory = Callable[[], Awaitable[ModelClient]]
UNIT_TEMPLATE = Path("/etc/systemd/system/research-graph@.service")
JOB_ID = re.compile(r"^[0-9]{8}T[0-9]{12}Z$")  # new_build_id(); the polkit rule allows exactly these
START_GRACE_S = 60  # a just-started unit may not be "activating" yet


class GraphJobRequest(BaseModel):
    concepts: bool = Field(default=True, description="incremental concept extraction first (costs money)")
    backup: bool = True
    force: bool = Field(default=False, description="rebuild even if nothing changed")


class GraphJobResult(BaseModel):
    job_id: str
    status: Literal["running", "done", "skipped", "failed"]
    reason: str = ""
    request: GraphJobRequest
    started_at: str
    finished_at: str | None = None
    fingerprint: str | None = None
    concepts: CheckedReport | None = None
    build: BuildSummary | None = None
    backup_objects: int = 0

    def line(self) -> str:
        parts = [f"graph job {self.job_id}: {self.status}"]
        if self.reason:
            parts.append(self.reason)
        if self.concepts is not None:
            c = self.concepts
            stopped = f", stopped: {c.stopped}" if c.stopped else ""
            parts.append(f"concepts +{c.extracted} (${c.spend_usd:.2f}){stopped}")
            if (a := c.audit) is not None:
                parts.append(f"spot-check {a.precision:.0%} on {a.sample} ({'pass' if a.passed else 'FAIL'})")
        if self.build is not None:
            parts.append(f"build {self.build.build_id}: {self.build.in_corpus} papers, {self.build.concepts} concepts")
        if self.backup_objects:
            parts.append(f"{self.backup_objects} objects backed up")
        return "; ".join(parts)


class GraphJobTrigger(BaseModel):
    started: GraphJobResult
    previous: GraphJobResult | None = None


def _now() -> str:
    return datetime.now(UTC).isoformat()


def build_fingerprint(paths: GraphPaths) -> str | None:
    build_id = paths.current()
    if build_id is None:
        return None
    con = open_build(paths.build_file(build_id))
    try:
        row = con.execute("SELECT value FROM build_info WHERE key = 'source_fingerprint'").fetchone()
    finally:
        con.close()
    return row[0] if row else None


class GraphUnit:
    """Starts ``research-graph@<job id>.service`` and reports whether it is still running."""

    def __init__(self, template: Path | None = None, systemctl: str = "systemctl") -> None:
        self.template, self.systemctl = template or UNIT_TEMPLATE, systemctl

    @property
    def available(self) -> bool:
        return self.template.exists()

    @staticmethod
    def name(job_id: str) -> str:
        if not JOB_ID.match(job_id):
            raise ValueError(f"not a graph job id: {job_id!r}")
        return f"research-graph@{job_id}.service"

    def start(self, job_id: str) -> None:
        proc = subprocess.run([self.systemctl, "start", "--no-block", self.name(job_id)],  # noqa: S603
                              capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"systemctl start {self.name(job_id)}: {proc.stderr.strip()[-300:]}")

    def running(self, job_id: str) -> bool:
        proc = subprocess.run([self.systemctl, "show", "-p", "ActiveState", "--value", self.name(job_id)],  # noqa: S603
                              capture_output=True, text=True, timeout=10, check=False)
        return proc.stdout.strip() in ("activating", "active", "reloading", "deactivating")


class GraphJobs:
    def __init__(self, paths: GraphPaths, ingest_db: Path, *, models: ModelsFactory | None = None,
                 raw: RawStore | None = None, settings: ExtractionSettings | None = None,
                 unit: GraphUnit | None = None) -> None:
        self.paths, self.ingest_db, self.models, self.raw = paths, ingest_db, models, raw
        self.settings = settings
        self.unit = unit if unit is not None and unit.available else None
        self._state = paths.root / "jobs.json"
        self._running = paths.root / "running.json"
        self.requests = paths.root / "requests"
        self._task: asyncio.Task[GraphJobResult] | None = None
        self._current: GraphJobResult | None = None

    def last(self) -> GraphJobResult | None:
        if self._state.exists():
            return GraphJobResult.model_validate_json(self._state.read_text())
        return None

    def _save(self, result: GraphJobResult) -> None:
        self.paths.root.mkdir(parents=True, exist_ok=True)
        tmp = self._state.with_suffix(".tmp")
        tmp.write_text(result.model_dump_json(indent=1))
        tmp.replace(self._state)

    @property
    def running(self) -> GraphJobResult | None:
        if self.unit is not None:
            return self._unit_running()
        return self._current if self._task is not None and not self._task.done() else None

    def _unit_running(self) -> GraphJobResult | None:
        """The job in ``running.json`` while its unit runs; once it ends, a unit that wrote no result is failed."""
        assert self.unit is not None
        if not self._running.exists():
            return None
        current = GraphJobResult.model_validate_json(self._running.read_text())
        last = self.last()
        if last is None or last.job_id != current.job_id:
            started = datetime.fromisoformat(current.started_at)
            if self.unit.running(current.job_id) or (datetime.now(UTC) - started).total_seconds() < START_GRACE_S:
                return current
            current.status, current.finished_at = "failed", _now()
            current.reason = f"{self.unit.name(current.job_id)} ended without a result (journalctl -u it)"
            self._save(current)
        self._running.unlink(missing_ok=True)
        return None

    def _trigger_unit(self, req: GraphJobRequest) -> GraphJobTrigger:
        assert self.unit is not None
        if (current := self._unit_running()) is not None:
            return GraphJobTrigger(started=current, previous=self.last())
        previous = self.last()
        result = GraphJobResult(job_id=new_build_id(), status="running", request=req, started_at=_now())
        self.requests.mkdir(parents=True, exist_ok=True)
        (self.requests / f"{result.job_id}.json").write_text(req.model_dump_json())
        self._running.write_text(result.model_dump_json(indent=1))
        try:
            self.unit.start(result.job_id)
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            result.status, result.reason, result.finished_at = "failed", f"{type(exc).__name__}: {exc}"[:500], _now()
            self._save(result)
            self._running.unlink(missing_ok=True)
        return GraphJobTrigger(started=result, previous=previous)

    async def run_unit_job(self, job_id: str) -> GraphJobResult:
        """The body of ``research-graph@<job id>.service``: run the request the API wrote, save the result."""
        GraphUnit.name(job_id)
        path = self.requests / f"{job_id}.json"
        req = GraphJobRequest.model_validate_json(path.read_text())
        try:
            return await self.run(req, GraphJobResult(job_id=job_id, status="running", request=req, started_at=_now()))
        finally:
            path.unlink(missing_ok=True)

    def trigger(self, req: GraphJobRequest) -> GraphJobTrigger:
        if self.unit is not None:
            return self._trigger_unit(req)
        if (current := self.running) is not None:
            return GraphJobTrigger(started=current, previous=self.last())
        previous = self.last()
        self._current = GraphJobResult(job_id=new_build_id(), status="running", request=req, started_at=_now())
        self._task = asyncio.create_task(self.run(req, self._current), name="graph-job")
        return GraphJobTrigger(started=self._current, previous=previous)

    async def wait(self) -> GraphJobResult | None:
        return await self._task if self._task is not None else None

    async def run(self, req: GraphJobRequest, result: GraphJobResult | None = None) -> GraphJobResult:
        result = result or GraphJobResult(job_id=new_build_id(), status="running", request=req, started_at=_now())
        try:
            await self._run(req, result)
        except Exception as exc:  # noqa: BLE001 - the result records any failure for the digest
            log.exception("graph job failed")
            result.status, result.reason = "failed", f"{type(exc).__name__}: {exc}"[:500]
        result.finished_at = _now()
        self._save(result)
        return result

    async def _run(self, req: GraphJobRequest, result: GraphJobResult) -> None:
        if not self.ingest_db.exists():
            result.status, result.reason = "skipped", f"no bulk job store at {self.ingest_db}"
            return
        source = JobStoreSource(self.ingest_db)
        result.fingerprint = await asyncio.to_thread(source.fingerprint)
        if req.concepts:
            if self.models is None:
                result.reason = "concepts skipped: no model providers in this process"
            else:
                result.concepts = await self._concepts(source, result.job_id)
        new_concepts = bool(result.concepts and result.concepts.extracted)
        changed = req.force or new_concepts or result.fingerprint != await asyncio.to_thread(
            build_fingerprint, self.paths)
        if not changed:
            result.status = "skipped"
            result.reason = "; ".join(r for r in (result.reason, "no new papers or concepts since the current build")
                                      if r)
            return
        result.build = await asyncio.to_thread(build_from_paths, self.paths, source, note=f"job {result.job_id}",
                                               fingerprint=result.fingerprint)
        if req.backup and self.raw is not None:
            manifest = await backup_build(self.paths.build_file(result.build.build_id), result.build.build_id, self.raw)
            result.backup_objects = len(manifest.objects) + 1
        elif req.backup:
            result.reason = "; ".join(r for r in (result.reason, "backup skipped: no raw store configured") if r)
        result.status = "done"

    async def _concepts(self, source: JobStoreSource, job_id: str) -> CheckedReport:
        assert self.models is not None
        works = await asyncio.to_thread(source.works)
        models = await self.models()
        store = ConceptStore(self.paths.concepts)
        try:
            return await extract_checked(works, store, models, run_id=job_id, settings=self.settings or load_settings())
        finally:
            store.close()
            await models.ledger.close()
