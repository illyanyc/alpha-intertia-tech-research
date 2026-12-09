"""Shared autonomy state under ``{state_dir}/autonomy``: the dashboard's pause and kill switch,
human checkpoints, the scheduler's status, and the daily digest. The API writes control and
resolves checkpoints; the scheduler reads control every tick and writes the rest.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import secrets
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, TypeAdapter

from research.selfdev.models import CheckpointKind, utcnow

_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class Control(BaseModel):
    paused: bool = False
    killed: bool = False
    reason: str = ""
    updated_at: datetime = Field(default_factory=utcnow)


class Checkpoint(BaseModel):
    """A decision only Illya can make. The scheduler never resolves one."""

    id: str
    kind: CheckpointKind
    detail: str
    ref: str = ""
    created_at: datetime = Field(default_factory=utcnow)
    resolved_at: datetime | None = None
    note: str = ""


_CHECKPOINTS = TypeAdapter(list[Checkpoint])


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class AutonomyStore:
    def __init__(self, state_dir: Path) -> None:
        self.root = state_dir / "autonomy"
        self.digests = self.root / "digests"

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".lock").open("a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def control(self) -> Control:
        path = self.root / "control.json"
        return Control.model_validate_json(path.read_text()) if path.exists() else Control()

    def set_control(self, **update: Any) -> Control:
        with self._locked():
            ctl = self.control().model_copy(update={**update, "updated_at": utcnow()})
            _write_atomic(self.root / "control.json", ctl.model_dump_json(indent=1))
        return ctl

    def checkpoints(self) -> list[Checkpoint]:
        path = self.root / "checkpoints.json"
        return _CHECKPOINTS.validate_json(path.read_text()) if path.exists() else []

    def open_checkpoints(self, kind: CheckpointKind | None = None) -> list[Checkpoint]:
        return [c for c in self.checkpoints() if c.resolved_at is None and (kind is None or c.kind == kind)]

    def add_checkpoint(self, kind: CheckpointKind, detail: str, ref: str = "") -> Checkpoint:
        """Open a checkpoint, unless an open one with the same kind and ref already exists."""
        with self._locked():
            items = self.checkpoints()
            for c in items:
                if c.resolved_at is None and c.kind == kind and c.ref == ref and (ref or c.detail == detail):
                    return c
            cp = Checkpoint(id=secrets.token_hex(4), kind=kind, detail=detail[:4000], ref=ref)
            items.append(cp)
            _write_atomic(self.root / "checkpoints.json", _CHECKPOINTS.dump_json(items, indent=1).decode())
        return cp

    def resolve_checkpoint(self, checkpoint_id: str, note: str = "") -> Checkpoint | None:
        with self._locked():
            items = self.checkpoints()
            found = next((c for c in items if c.id == checkpoint_id and c.resolved_at is None), None)
            if found is None:
                return None
            found.resolved_at, found.note = utcnow(), note[:1000]
            _write_atomic(self.root / "checkpoints.json", _CHECKPOINTS.dump_json(items, indent=1).decode())
        return found

    def status(self) -> dict[str, Any]:
        path = self.root / "status.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def write_status(self, status: dict[str, Any]) -> None:
        _write_atomic(self.root / "status.json", json.dumps(status, indent=1, default=str))

    def append_digest(self, text: str, when: datetime | None = None) -> Path:
        when = when or utcnow()
        day = when.astimezone(UTC).date().isoformat()
        path = self.digests / f"{day}.md"
        with self._locked():
            self.digests.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text(f"# Daily digest {day} (UTC)\n\n"
                                "What the autonomous loop ran, changed, and rolled back.\n\n")
            with path.open("a") as fh:
                fh.write(f"- {when.astimezone(UTC).strftime('%H:%M')} UTC: {text.strip()}\n")
        return path

    def digest_days(self, limit: int = 30) -> list[str]:
        if not self.digests.exists():
            return []
        return sorted((p.stem for p in self.digests.glob("*.md") if _DAY.match(p.stem)), reverse=True)[:limit]

    def digest(self, day: date | str) -> str | None:
        name = day.isoformat() if isinstance(day, date) else day
        if not _DAY.match(name):
            return None
        path = self.digests / f"{name}.md"
        return path.read_text() if path.exists() else None
