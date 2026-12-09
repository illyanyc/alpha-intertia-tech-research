"""Workers, one-time registration codes, and the remote job queue, in one SQLite file.

A worker registers once with a code from the dashboard and gets a bearer token; only its SHA-256 is
stored. It then polls ``claim`` for a job targeted at its name. A claim is a lease: a random lease id
that expires unless renewed. An expired lease puts the job back in the queue; after ``max_attempts``
claims, or when its worker is revoked or stays offline, the dispatcher takes the job back for cloud.
"""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from research.epoch import EpochSpec
from research.workers.models import CLOUD, Heartbeat, JobView, WorkerView

CODE_TTL_S = 900.0
LEASE_S = 90.0
OFFLINE_AFTER_S = 60.0
MAX_ATTEMPTS = 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS workers (
    id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, token_sha256 TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL, revoked_at TEXT, last_heartbeat TEXT, heartbeat TEXT
);
CREATE TABLE IF NOT EXISTS codes (
    code_sha256 TEXT PRIMARY KEY, name TEXT, expires_at TEXT NOT NULL, used_at TEXT
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, spec TEXT NOT NULL, target TEXT NOT NULL, status TEXT NOT NULL,
    worker_id TEXT, lease_id TEXT UNIQUE, lease_expires_at TEXT, attempts INTEGER NOT NULL DEFAULT 0,
    cancel_requested INTEGER NOT NULL DEFAULT 0, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


def _dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


class RegistrationError(ValueError):
    pass


class WorkerRegistry:
    def __init__(self, path: Path, *, clock: Callable[[], datetime] | None = None, lease_s: float = LEASE_S,
                 offline_after_s: float = OFFLINE_AFTER_S, max_attempts: int = MAX_ATTEMPTS) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._clock = clock or (lambda: datetime.now(UTC))
        self.lease_s = lease_s
        self.offline_after_s = offline_after_s
        self.max_attempts = max_attempts
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)
            self._db.commit()

    def close(self) -> None:
        self._db.close()

    def now(self) -> datetime:
        return self._clock()

    def _exec(self, sql: str, args: tuple | list = ()) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._db.execute(sql, args)
            rows = cur.fetchall()
            self._db.commit()
        return rows

    def _changed(self, sql: str, args: tuple | list = ()) -> int:
        with self._lock:
            cur = self._db.execute(sql, args)
            self._db.commit()
            return cur.rowcount

    # ------------------------------------------------------------ settings

    def setting(self, key: str, default: str) -> str:
        rows = self._exec("SELECT value FROM settings WHERE key = ?", (key,))
        return rows[0]["value"] if rows else default

    def set_setting(self, key: str, value: str) -> None:
        self._exec("INSERT INTO settings VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                   (key, value))

    def default_target(self) -> str:
        target = self.setting("default_target", CLOUD)
        return target if target == CLOUD or self.active(target) else CLOUD

    def set_default_target(self, target: str) -> str:
        if target != CLOUD and not self.active(target):
            raise RegistrationError(f"no registered worker named {target!r}")
        self.set_setting("default_target", target)
        return target

    def fallback_to_cloud(self) -> bool:
        return self.setting("fallback_to_cloud", "1") == "1"

    def set_fallback_to_cloud(self, value: bool) -> None:
        self.set_setting("fallback_to_cloud", "1" if value else "0")

    # ------------------------------------------------------------ registration

    def issue_code(self, name: str | None = None, ttl_s: float = CODE_TTL_S) -> str:
        code = secrets.token_urlsafe(24)
        self._exec("INSERT INTO codes VALUES (?, ?, ?, NULL)",
                   (sha256(code), name, _iso(self.now() + timedelta(seconds=ttl_s))))
        return code

    def register(self, code: str, name: str) -> tuple[str, str]:
        """Spend a code; returns (worker id, token). Re-registering a name replaces its token."""
        now = self.now()
        rows = self._exec("SELECT * FROM codes WHERE code_sha256 = ?", (sha256(code),))
        if not rows or rows[0]["used_at"] or _dt(rows[0]["expires_at"]) <= now:
            raise RegistrationError("registration code is invalid, used, or expired; make a new one on the dashboard")
        if rows[0]["name"] and rows[0]["name"] != name:
            raise RegistrationError(f"this code is for worker {rows[0]['name']!r}")
        if name == CLOUD:
            raise RegistrationError("'cloud' is reserved")
        if not self._changed("UPDATE codes SET used_at = ? WHERE code_sha256 = ? AND used_at IS NULL",
                             (_iso(now), sha256(code))):
            raise RegistrationError("registration code was already used")
        token = "rw_" + secrets.token_urlsafe(32)
        existing = self._exec("SELECT id FROM workers WHERE name = ?", (name,))
        if existing:
            worker_id = existing[0]["id"]
            self._exec("UPDATE workers SET token_sha256 = ?, revoked_at = NULL WHERE id = ?",
                       (sha256(token), worker_id))
        else:
            worker_id = "w_" + secrets.token_hex(6)
            self._exec("INSERT INTO workers (id, name, token_sha256, created_at) VALUES (?, ?, ?, ?)",
                       (worker_id, name, sha256(token), _iso(now)))
        return worker_id, token

    def authenticate(self, token: str) -> WorkerView | None:
        rows = self._exec("SELECT * FROM workers WHERE token_sha256 = ? AND revoked_at IS NULL", (sha256(token),))
        return self._worker(rows[0]) if rows else None

    def revoke(self, worker_id: str) -> WorkerView | None:
        """The token stops working at once; the worker's leased jobs go back to the queue."""
        if not self._changed("UPDATE workers SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
                             (_iso(self.now()), worker_id)):
            return None
        self._exec("UPDATE jobs SET status = 'queued', worker_id = NULL, lease_id = NULL, lease_expires_at = NULL, "
                   "updated_at = ? WHERE worker_id = ? AND status = 'leased'", (_iso(self.now()), worker_id))
        return self.worker(worker_id)

    # ------------------------------------------------------------ workers

    def _worker(self, row: sqlite3.Row) -> WorkerView:
        last = _dt(row["last_heartbeat"])
        revoked = row["revoked_at"] is not None
        online = (not revoked and last is not None
                  and (self.now() - last).total_seconds() <= self.offline_after_s)
        return WorkerView(id=row["id"], name=row["name"], created_at=_dt(row["created_at"]), revoked=revoked,
                          online=online, last_heartbeat=last,
                          heartbeat=Heartbeat.model_validate_json(row["heartbeat"]) if row["heartbeat"] else None)

    def worker(self, worker_id: str) -> WorkerView | None:
        rows = self._exec("SELECT * FROM workers WHERE id = ?", (worker_id,))
        return self._worker(rows[0]) if rows else None

    def by_name(self, name: str) -> WorkerView | None:
        rows = self._exec("SELECT * FROM workers WHERE name = ?", (name,))
        return self._worker(rows[0]) if rows else None

    def active(self, name: str) -> bool:
        w = self.by_name(name)
        return w is not None and not w.revoked

    def workers(self) -> list[WorkerView]:
        return [self._worker(r) for r in self._exec("SELECT * FROM workers ORDER BY revoked_at IS NOT NULL, name")]

    def heartbeat(self, worker_id: str, beat: Heartbeat) -> None:
        self._exec("UPDATE workers SET last_heartbeat = ?, heartbeat = ? WHERE id = ? AND revoked_at IS NULL",
                   (_iso(self.now()), beat.model_dump_json(), worker_id))

    # ------------------------------------------------------------ jobs

    def _job(self, row: sqlite3.Row) -> JobView:
        return JobView(id=row["id"], target=row["target"], status=row["status"], worker_id=row["worker_id"],
                       attempts=row["attempts"], created_at=_dt(row["created_at"]),
                       updated_at=_dt(row["updated_at"]), lease_expires_at=_dt(row["lease_expires_at"]),
                       cancel_requested=bool(row["cancel_requested"]), error=row["error"],
                       spec=EpochSpec.model_validate_json(row["spec"]))

    def enqueue(self, spec: EpochSpec, target: str) -> JobView:
        assert spec.epoch_id, "submit assigns the epoch id"
        now = _iso(self.now())
        self._exec("INSERT INTO jobs (id, spec, target, status, created_at, updated_at) "
                   "VALUES (?, ?, ?, 'queued', ?, ?)",
                   (spec.epoch_id, spec.model_dump_json(), target, now, now))
        job = self.job(spec.epoch_id)
        assert job is not None
        return job

    def job(self, job_id: str) -> JobView | None:
        rows = self._exec("SELECT * FROM jobs WHERE id = ?", (job_id,))
        return self._job(rows[0]) if rows else None

    def jobs(self, limit: int = 20) -> list[JobView]:
        return [self._job(r) for r in self._exec("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))]

    def expire_leases(self) -> int:
        """Expired leases go back to the queue. Returns how many."""
        now = _iso(self.now())
        return self._changed("UPDATE jobs SET status = 'queued', worker_id = NULL, lease_id = NULL, "
                             "lease_expires_at = NULL, updated_at = ? WHERE status = 'leased' AND lease_expires_at < ?",
                             (now, now))

    def claim(self, worker: WorkerView) -> tuple[JobView, str] | None:
        """The oldest queued job for this worker, leased to it. Cancelled jobs are never handed out."""
        self.expire_leases()
        rows = self._exec("SELECT id FROM jobs WHERE status = 'queued' AND target = ? AND cancel_requested = 0 "
                          "AND attempts < ? ORDER BY created_at LIMIT 1", (worker.name, self.max_attempts))
        if not rows:
            return None
        lease_id = secrets.token_urlsafe(18)
        now = self.now()
        if not self._changed(
            "UPDATE jobs SET status = 'leased', worker_id = ?, lease_id = ?, lease_expires_at = ?, "
            "attempts = attempts + 1, updated_at = ? WHERE id = ? AND status = 'queued'",
            (worker.id, lease_id, _iso(now + timedelta(seconds=self.lease_s)), _iso(now), rows[0]["id"]),
        ):
            return None
        job = self.job(rows[0]["id"])
        assert job is not None
        return job, lease_id

    def leased(self, lease_id: str, worker_id: str) -> JobView | None:
        """The job behind a live lease held by this worker, else None."""
        rows = self._exec("SELECT * FROM jobs WHERE lease_id = ? AND worker_id = ? AND status = 'leased' "
                          "AND lease_expires_at >= ?", (lease_id, worker_id, _iso(self.now())))
        return self._job(rows[0]) if rows else None

    def renew(self, lease_id: str, worker_id: str) -> JobView | None:
        job = self.leased(lease_id, worker_id)
        if job is None:
            return None
        self._exec("UPDATE jobs SET lease_expires_at = ?, updated_at = ? WHERE lease_id = ?",
                   (_iso(self.now() + timedelta(seconds=self.lease_s)), _iso(self.now()), lease_id))
        return job

    def finish(self, lease_id: str, worker_id: str, *, ok: bool, error: str | None = None) -> JobView | None:
        job = self.leased(lease_id, worker_id)
        if job is None:
            return None
        self._exec("UPDATE jobs SET status = ?, error = ?, lease_id = NULL, lease_expires_at = NULL, updated_at = ? "
                   "WHERE id = ?", ("done" if ok else "cancelled" if job.cancel_requested else "failed",
                                    error, _iso(self.now()), job.id))
        return self.job(job.id)

    def request_cancel(self, job_id: str) -> None:
        """A queued job is cancelled now; a leased one is cancelled by its worker at the next renewal."""
        now = _iso(self.now())
        self._exec("UPDATE jobs SET cancel_requested = 1, updated_at = ? WHERE id = ?", (now, job_id))
        self._exec("UPDATE jobs SET status = 'cancelled', updated_at = ? WHERE id = ? AND status = 'queued'",
                   (now, job_id))

    def take_back(self, job_id: str, reason: str) -> bool:
        """Atomically move a queued (or failed) job to ``fallback`` so no worker can claim it; cloud runs it."""
        return bool(self._changed("UPDATE jobs SET status = 'fallback', error = ?, updated_at = ? "
                                  "WHERE id = ? AND status IN ('queued', 'failed')",
                                  (reason, _iso(self.now()), job_id)))

    def fallback_reason(self, job: JobView, waited_s: float, fallback_after_s: float) -> str | None:
        """Why a queued job should run on cloud instead, or None to keep waiting for its worker."""
        if job.status != "queued":
            return None
        worker = self.by_name(job.target)
        if worker is None or worker.revoked:
            return f"worker {job.target!r} is revoked or unknown"
        if job.attempts >= self.max_attempts:
            return f"worker {job.target!r} lost the lease {job.attempts} times"
        if not worker.online and waited_s >= fallback_after_s:
            return f"worker {job.target!r} offline for {waited_s:.0f}s"
        return None

    def counts(self) -> dict[str, int]:
        return {r["status"]: r["n"] for r in self._exec("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")}
