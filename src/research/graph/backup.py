"""Parquet copies of a build in the private bucket: ``graph/<build_id>/<table>.parquet`` plus ``manifest.json``.

Objects go through the bulk ingest's raw store (``RAW_STORE=s3`` writes to the private Spaces bucket with a
private ACL; ``local`` writes under ``state/raw``). Builds are immutable, so a backup is written once.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from pydantic import BaseModel

from research.bulk.rawstore import RawStore
from research.graph.store import TABLES, open_build

PARQUET = "application/vnd.apache.parquet"


class BackupManifest(BaseModel):
    build_id: str
    backend: str
    objects: dict[str, dict[str, str | int]]


async def backup_build(build_file: Path, build_id: str, raw: RawStore) -> BackupManifest:
    objects: dict[str, dict[str, str | int]] = {}
    con = open_build(build_file)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for table in TABLES:
                out = Path(tmp) / f"{table}.parquet"
                con.execute(f"COPY (SELECT * FROM {table}) TO '{out}' (FORMAT parquet, COMPRESSION zstd)")  # noqa: S608
                data = out.read_bytes()
                rows = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # noqa: S608
                key = f"graph/{build_id}/{table}.parquet"
                await raw.put_at(key, data, PARQUET)
                objects[table] = {"key": key, "rows": int(rows), "bytes": len(data),
                                  "sha256": hashlib.sha256(data).hexdigest()}
    finally:
        con.close()
    manifest = BackupManifest(build_id=build_id, backend=raw.backend, objects=objects)
    await raw.put_at(f"graph/{build_id}/manifest.json", json.dumps(manifest.model_dump(), indent=1).encode(),
                     "application/json")
    return manifest
