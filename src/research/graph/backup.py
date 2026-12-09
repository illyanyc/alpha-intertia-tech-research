"""Parquet copies of a build in the private bucket: ``graph/<build_id>/<table>.parquet`` plus ``manifest.json``.

Objects go through the bulk ingest's raw store (``RAW_STORE=s3`` writes to the private Spaces bucket with a
private ACL; ``local`` writes under ``state/raw``). Builds are immutable, so a backup is written once.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from research.config import Settings
from research.graph.store import TABLES, open_build

try:  # the bulk ingest's storage interface; absent until that module is on main
    from research.bulk.rawstore import raw_store_from_settings
except ImportError:  # pragma: no cover - depends on which branches are merged
    raw_store_from_settings = None

PARQUET = "application/vnd.apache.parquet"


class ObjectSink(Protocol):
    async def put_at(self, key: str, data: bytes, content_type: str) -> Any: ...


class LocalObjectSink:
    """Same layout as the raw store's local backend (``state/raw/<key>``)."""

    def __init__(self, root: Path) -> None:
        self.root = root

    async def put_at(self, key: str, data: bytes, content_type: str) -> str:
        if key.startswith("/") or ".." in key.split("/"):
            raise ValueError(f"unsafe object key {key!r}")
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.rename(path)
        return key


def sink_from_settings(settings: Settings) -> ObjectSink:
    if raw_store_from_settings is not None:
        return raw_store_from_settings(settings)
    return LocalObjectSink(settings.state_dir / "raw")


class BackupManifest(BaseModel):
    build_id: str
    objects: dict[str, dict[str, Any]]


async def backup_build(build_file: Path, build_id: str, sink: ObjectSink) -> BackupManifest:
    objects: dict[str, dict[str, Any]] = {}
    con = open_build(build_file)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for table in TABLES:
                out = Path(tmp) / f"{table}.parquet"
                con.execute(f"COPY (SELECT * FROM {table}) TO '{out}' (FORMAT parquet, COMPRESSION zstd)")  # noqa: S608
                data = out.read_bytes()
                rows = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # noqa: S608
                key = f"graph/{build_id}/{table}.parquet"
                await sink.put_at(key, data, PARQUET)
                objects[table] = {"key": key, "rows": int(rows), "bytes": len(data),
                                  "sha256": hashlib.sha256(data).hexdigest()}
    finally:
        con.close()
    manifest = BackupManifest(build_id=build_id, objects=objects)
    await sink.put_at(f"graph/{build_id}/manifest.json", json.dumps(manifest.model_dump(), indent=1).encode(),
                      "application/json")
    return manifest
