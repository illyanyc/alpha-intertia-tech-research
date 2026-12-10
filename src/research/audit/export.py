"""Nightly export of the audit log to one or more targets, never overwriting what is already there.

Each run asks the writer for a checkpoint at the head, then writes, per target, one bundle with the
events since that target's last export (``chat-log-<date>-<from>-<to>.jsonl.gz``: a header line with
the range, the hashes it chains from and to, the public key and the signed checkpoint, then one event
per line) and ``checkpoints-<date>.json`` (every checkpoint so far). ``verify_export`` checks a
directory of bundles on its own, against a pinned public key.

Targets come from ``AUDIT_EXPORT_TARGETS`` (comma-separated), so moving to another store is a config
change:

    file:///var/lib/research-audit-exports      files created exclusively, mode 440
    s3://bucket/prefix                          S3 or DigitalOcean Spaces; AUDIT_S3_ENDPOINT, AUDIT_S3_REGION,
                                                AUDIT_S3_ACCESS_KEY_ID, AUDIT_S3_SECRET_ACCESS_KEY, and for
                                                Object Lock AUDIT_S3_LOCK_MODE (COMPLIANCE|GOVERNANCE) with
                                                AUDIT_S3_LOCK_DAYS
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError

from research.audit.chain import GENESIS, Checkpoint, Event, Report, verify
from research.audit.log import AuditLog

FORMAT = "research.audit.bundle"


class Target(Protocol):
    name: str

    def exists(self, name: str) -> bool: ...
    def put(self, name: str, data: bytes) -> None: ...


class FileTarget:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.name = f"file://{root}"

    def exists(self, name: str) -> bool:
        return (self.root / name).exists()

    def put(self, name: str, data: bytes) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / name
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o440)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())


class S3Target:
    def __init__(self, bucket: str, prefix: str, env: Mapping[str, str], client: Any = None) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
        self.name = f"s3://{bucket}/{self.prefix}"
        self.lock_mode = env.get("AUDIT_S3_LOCK_MODE") or None
        self.lock_days = int(env.get("AUDIT_S3_LOCK_DAYS") or 0)
        self.client = client or boto3.client(
            "s3", endpoint_url=env.get("AUDIT_S3_ENDPOINT") or None, region_name=env.get("AUDIT_S3_REGION") or None,
            aws_access_key_id=env.get("AUDIT_S3_ACCESS_KEY_ID") or None,
            aws_secret_access_key=env.get("AUDIT_S3_SECRET_ACCESS_KEY") or None)

    def exists(self, name: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=self.prefix + name)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise
        return True

    def put(self, name: str, data: bytes) -> None:
        extra: dict[str, Any] = {}
        if self.lock_mode and self.lock_days > 0:
            extra = {"ObjectLockMode": self.lock_mode,
                     "ObjectLockRetainUntilDate": datetime.now(UTC) + timedelta(days=self.lock_days)}
        md5 = base64.b64encode(hashlib.md5(data, usedforsecurity=False).digest()).decode()
        self.client.put_object(Bucket=self.bucket, Key=self.prefix + name, Body=data, ContentMD5=md5, **extra)


def parse_targets(spec: str, env: Mapping[str, str]) -> list[Target]:
    targets: list[Target] = []
    for raw in filter(None, (s.strip() for s in spec.split(","))):
        url = urlparse(raw)
        match url.scheme:
            case "file":
                targets.append(FileTarget(Path(url.path)))
            case "s3":
                targets.append(S3Target(url.netloc, url.path, env))
            case _:
                raise ValueError(f"unsupported export target {raw!r} (use file:// or s3://)")
    return targets


@dataclass
class Bundle:
    name: str
    data: bytes
    from_seq: int
    to_seq: int


def build_bundle(audit: AuditLog, after: int, checkpoint: Checkpoint, date: str) -> Bundle | None:
    if checkpoint.seq <= after:
        return None
    prev = audit.event(after).hash if after else GENESIS
    events = list(audit.events(after=after, upto=checkpoint.seq))
    header = {"format": FORMAT, "version": 1, "from_seq": after + 1, "to_seq": checkpoint.seq, "prev_hash": prev,
              "head_hash": events[-1].hash, "public_key": checkpoint.public_key, "checkpoint": checkpoint.to_dict()}
    lines = [json.dumps(header, sort_keys=True)] + [json.dumps(e.to_dict(), sort_keys=True) for e in events]
    data = gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0)
    return Bundle(f"chat-log-{date}-{after + 1:08d}-{checkpoint.seq:08d}.jsonl.gz", data, after + 1, checkpoint.seq)


class ExportState:
    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.execute("CREATE TABLE IF NOT EXISTS exports (target TEXT PRIMARY KEY, last_seq INTEGER NOT NULL, "
                        "updated_at TEXT NOT NULL)")

    def last(self, target: str) -> int:
        row = self.db.execute("SELECT last_seq FROM exports WHERE target = ?", (target,)).fetchone()
        return int(row[0]) if row else 0

    def set(self, target: str, seq: int) -> None:
        self.db.execute("INSERT INTO exports VALUES (?, ?, ?) ON CONFLICT (target) DO UPDATE SET "
                        "last_seq = excluded.last_seq, updated_at = excluded.updated_at",
                        (target, seq, datetime.now(UTC).isoformat()))


@dataclass
class ExportResult:
    target: str
    written: list[str] = field(default_factory=list)
    error: str | None = None


def export(audit: AuditLog, checkpoint: Checkpoint | None, targets: list[Target], state: ExportState,
           now: datetime | None = None) -> list[ExportResult]:
    """Write each target's new range up to ``checkpoint``. One failing target does not stop the others."""
    date = (now or datetime.now(UTC)).strftime("%Y-%m-%d")
    cps = audit.checkpoints()
    results = []
    for target in targets:
        res = ExportResult(target.name)
        try:
            if checkpoint is not None:
                bundle = build_bundle(audit, state.last(target.name), checkpoint, date)
                if bundle is not None:
                    if not target.exists(bundle.name):
                        target.put(bundle.name, bundle.data)
                        res.written.append(bundle.name)
                    state.set(target.name, bundle.to_seq)
            name = f"checkpoints-{date}.json"
            if cps and not target.exists(name):
                target.put(name, json.dumps({"public_key": cps[-1].public_key,
                                             "checkpoints": [c.to_dict() for c in cps]}, indent=1).encode())
                res.written.append(name)
        except Exception as exc:  # noqa: BLE001 - reported per target; the next run retries the same range
            res.error = f"{type(exc).__name__}: {exc}"
        results.append(res)
    return results


def read_bundle(path: Path) -> tuple[dict[str, Any], list[Event]]:
    lines = gzip.decompress(path.read_bytes()).decode().splitlines()
    header = json.loads(lines[0])
    if header.get("format") != FORMAT:
        raise ValueError(f"{path.name} is not an audit bundle")
    return header, [Event.from_dict(json.loads(line)) for line in lines[1:] if line.strip()]


def verify_export(root: Path, pinned_key: str | None = None) -> Report:
    """Chain every bundle in ``root`` end to end and check each bundle's signed checkpoint."""
    bundles = sorted(root.glob("chat-log-*.jsonl.gz"), key=lambda p: read_bundle(p)[0]["from_seq"])
    events: list[Event] = []
    checkpoints: dict[int, Checkpoint] = {}
    for path in bundles:
        header, evs = read_bundle(path)
        events.extend(evs)
        cp = Checkpoint.from_dict(header["checkpoint"])
        checkpoints[cp.id] = cp
    for path in sorted(root.glob("checkpoints-*.json")):
        for d in json.loads(path.read_text())["checkpoints"]:
            checkpoints.setdefault(d["id"], Checkpoint.from_dict(d))
    covered = [c for c in checkpoints.values() if c.seq <= (events[-1].seq if events else 0)]
    report = verify(events, covered, pinned_key=pinned_key)
    if not bundles:
        report.add("empty", f"no bundles in {root}")
    return report
