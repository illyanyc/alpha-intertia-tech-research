"""Epoch queue: an ``asyncio.Queue``, one epoch at a time. No Redis.

One epoch at a time also keeps an unpinned namespace inside its 16 concurrent queries. Pause stops
new epochs from starting; cancel stops the running one (its record is still written).

Each epoch runs on a target: ``cloud`` (this process) or a registered worker. A worker epoch is
handed to the dispatcher, which waits for the worker's record; if the worker is gone the epoch
falls back to cloud under the same epoch id.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, TypeAdapter

from research.epoch import EpochRecord, EpochRunner, EpochSpec, new_epoch_id
from research.workers.dispatch import Fallback, RemoteDispatcher
from research.workers.models import CLOUD

log = logging.getLogger("research.queue")
MAX_EVENTS = 500
PENDING = TypeAdapter(list[EpochSpec])


class LiveEvent(BaseModel):
    at: datetime
    epoch_id: str
    kind: str
    payload: dict[str, Any]


class QueueState(BaseModel):
    paused: bool
    running: str | None
    running_corpus: str | None = None
    running_target: str | None = None
    queued: list[EpochSpec]
    held: list[EpochSpec] = Field(default_factory=list)  # normal epochs waiting out a provider billing block
    last_error: str | None = None
    events: list[LiveEvent] = Field(default_factory=list)


class EpochManager:
    def __init__(self, runner: EpochRunner, dispatcher: RemoteDispatcher | None = None, *,
                 pending_path: Path | None = None, hold: Callable[[EpochSpec], str | None] | None = None) -> None:
        """``pending_path`` keeps queued (not yet started) specs across a restart: a deploy drains the running
        epoch, and without it the restart dropped every epoch still waiting behind it. ``hold`` returns why a
        spec must not start yet (a provider billing block); held specs wait for ``release_held``."""
        self.runner = runner
        self.dispatcher = dispatcher
        self.pending_path = pending_path
        self.hold = hold
        self.queue: asyncio.Queue[EpochSpec] = asyncio.Queue()
        self._pending: list[EpochSpec] = []
        self._held: list[EpochSpec] = []
        self._resume = asyncio.Event()
        self._resume.set()
        self._worker: asyncio.Task[None] | None = None
        self._current: asyncio.Task[EpochRecord | None] | None = None
        self.running: str | None = None
        self.running_corpus: str | None = None
        self.running_target: str | None = None
        self.last_error: str | None = None
        self.events: deque[LiveEvent] = deque(maxlen=MAX_EVENTS)
        runner.observer = self.observe

    async def observe(self, epoch_id: str, kind: str, payload: dict[str, Any]) -> None:
        self.events.append(LiveEvent(at=datetime.now(UTC), epoch_id=epoch_id, kind=kind, payload=payload))

    def start(self) -> None:
        if self._worker is None:
            for spec in self._load_pending():
                self._pending.append(spec)
                self.queue.put_nowait(spec)
            self._worker = asyncio.create_task(self._loop(), name="epoch-queue")

    def _load_pending(self) -> list[EpochSpec]:
        if self.pending_path is None or not self.pending_path.exists():
            return []
        try:
            return PENDING.validate_json(self.pending_path.read_text())
        except ValueError:
            log.exception("unreadable queue file %s; starting with an empty queue", self.pending_path)
            return []

    def _save_pending(self) -> None:
        if self.pending_path is None:
            return
        tmp = self.pending_path.with_suffix(".tmp")
        tmp.write_bytes(PENDING.dump_json(self._held + self._pending))
        tmp.replace(self.pending_path)

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None

    def submit(self, spec: EpochSpec) -> EpochSpec:
        spec = spec.model_copy(update={"epoch_id": spec.epoch_id or new_epoch_id()})
        self._pending.append(spec)
        self._save_pending()
        self.queue.put_nowait(spec)
        return spec

    def pause(self) -> None:
        self._resume.clear()

    def resume(self) -> None:
        self._resume.set()

    def release_held(self) -> int:
        """Queue the held specs again, in their order; returns how many."""
        held, self._held = self._held, []
        for spec in held:
            self._pending.append(spec)
            self.queue.put_nowait(spec)
        self._save_pending()
        return len(held)

    def cancel_current(self) -> bool:
        if self._current is not None and not self._current.done():
            self._current.cancel()
            return True
        return False

    def state(self, events: int = 100) -> QueueState:
        return QueueState(paused=not self._resume.is_set(), running=self.running, running_corpus=self.running_corpus,
                          running_target=self.running_target, queued=list(self._pending), held=list(self._held),
                          last_error=self.last_error, events=list(self.events)[-events:])

    def target_for(self, spec: EpochSpec) -> str:
        return self.dispatcher.target_for(spec) if self.dispatcher is not None else CLOUD

    async def _run(self, spec: EpochSpec) -> EpochRecord | None:
        target = self.target_for(spec)
        self.running_target = target
        if target != CLOUD and self.dispatcher is not None:
            try:
                return await self.dispatcher.run(spec, target, self.observe)
            except Fallback as exc:
                log.warning("epoch %s falls back to cloud: %s", spec.epoch_id, exc)
                await self.observe(spec.epoch_id or "", "fallback", {"from": target, "reason": str(exc)})
                self.running_target = CLOUD
        return await self.runner.run(spec)

    async def _loop(self) -> None:
        while True:
            spec = await self.queue.get()
            await self._resume.wait()
            if spec in self._pending:
                self._pending.remove(spec)
                self._save_pending()
            if self.hold is not None and (why := self.hold(spec)):
                self._held.append(spec)
                self._save_pending()
                await self.observe(spec.epoch_id or "", "held", {"reason": why})
                self.queue.task_done()
                continue
            self.running, self.running_corpus = spec.epoch_id, spec.corpus
            self._current = asyncio.create_task(self._run(spec), name=f"epoch-{spec.epoch_id}")
            try:
                record = await self._current
                # The epoch swallows cancellation to write its record; a stop() of this loop still stops it.
                if (me := asyncio.current_task()) is not None and me.cancelling():
                    raise asyncio.CancelledError
                if record is not None:
                    log.info("epoch %s finished: %s", record.epoch_id, record.outcome)
            except asyncio.CancelledError:
                if (me := asyncio.current_task()) is not None and me.cancelling():
                    raise
                log.info("epoch %s cancelled before it started", spec.epoch_id)
            except Exception as exc:  # noqa: BLE001 - e.g. caps not confirmed; the queue keeps running
                self.last_error = f"{spec.epoch_id}: {type(exc).__name__}: {exc}"
                await self.observe(spec.epoch_id or "", "rejected", {"error": self.last_error})
            finally:
                self.running = self.running_corpus = None
                self.running_target = None
                self._current = None
                self.queue.task_done()
