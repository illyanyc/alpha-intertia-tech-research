"""Epoch queue: an ``asyncio.Queue``, one epoch at a time. No Redis.

One epoch at a time also keeps an unpinned namespace inside its 16 concurrent queries. Pause stops
new epochs from starting; cancel stops the running one (its record is still written).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from research.epoch import EpochRecord, EpochRunner, EpochSpec, new_epoch_id

log = logging.getLogger("research.queue")
MAX_EVENTS = 500


class LiveEvent(BaseModel):
    at: datetime
    epoch_id: str
    kind: str
    payload: dict[str, Any]


class QueueState(BaseModel):
    paused: bool
    running: str | None
    queued: list[EpochSpec]
    last_error: str | None = None
    events: list[LiveEvent] = Field(default_factory=list)


class EpochManager:
    def __init__(self, runner: EpochRunner) -> None:
        self.runner = runner
        self.queue: asyncio.Queue[EpochSpec] = asyncio.Queue()
        self._pending: list[EpochSpec] = []
        self._resume = asyncio.Event()
        self._resume.set()
        self._worker: asyncio.Task[None] | None = None
        self._current: asyncio.Task[EpochRecord] | None = None
        self.running: str | None = None
        self.last_error: str | None = None
        self.events: deque[LiveEvent] = deque(maxlen=MAX_EVENTS)
        runner.observer = self._observe

    async def _observe(self, epoch_id: str, kind: str, payload: dict[str, Any]) -> None:
        self.events.append(LiveEvent(at=datetime.now(UTC), epoch_id=epoch_id, kind=kind, payload=payload))

    def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._loop(), name="epoch-queue")

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None

    def submit(self, spec: EpochSpec) -> EpochSpec:
        spec = spec.model_copy(update={"epoch_id": spec.epoch_id or new_epoch_id()})
        self._pending.append(spec)
        self.queue.put_nowait(spec)
        return spec

    def pause(self) -> None:
        self._resume.clear()

    def resume(self) -> None:
        self._resume.set()

    def cancel_current(self) -> bool:
        if self._current is not None and not self._current.done():
            self._current.cancel()
            return True
        return False

    def state(self, events: int = 100) -> QueueState:
        return QueueState(paused=not self._resume.is_set(), running=self.running, queued=list(self._pending),
                          last_error=self.last_error, events=list(self.events)[-events:])

    async def _loop(self) -> None:
        while True:
            spec = await self.queue.get()
            await self._resume.wait()
            if spec in self._pending:
                self._pending.remove(spec)
            self.running = spec.epoch_id
            self._current = asyncio.create_task(self.runner.run(spec), name=f"epoch-{spec.epoch_id}")
            try:
                record = await self._current
                log.info("epoch %s finished: %s", record.epoch_id, record.outcome)
            except Exception as exc:  # noqa: BLE001 - e.g. caps not confirmed; the queue keeps running
                self.last_error = f"{spec.epoch_id}: {type(exc).__name__}: {exc}"
                await self._observe(spec.epoch_id or "", "rejected", {"error": self.last_error})
            finally:
                self.running = None
                self._current = None
                self.queue.task_done()
