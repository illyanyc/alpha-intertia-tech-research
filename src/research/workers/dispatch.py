"""Send one epoch to a worker and wait for its record; fall back to cloud when the worker is gone."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from research.epoch import EpochRecord, EpochSpec, LocalRecordSink
from research.workers.models import CLOUD
from research.workers.registry import WorkerRegistry

log = logging.getLogger("research.workers.dispatch")
FALLBACK_AFTER_S = 120.0

Notify = Callable[[str, str, dict[str, Any]], Awaitable[None]]


class Fallback(Exception):  # noqa: N818 - a signal, not an error
    """The worker cannot run this epoch; run it on cloud."""


class RemoteDispatcher:
    def __init__(self, registry: WorkerRegistry, sink: LocalRecordSink, *, poll_s: float = 1.0,
                 fallback_after_s: float = FALLBACK_AFTER_S) -> None:
        self.registry = registry
        self.sink = sink
        self.poll_s = poll_s
        self.fallback_after_s = fallback_after_s

    def target_for(self, spec: EpochSpec) -> str:
        return spec.target or self.registry.default_target()

    async def run(self, spec: EpochSpec, target: str, notify: Notify) -> EpochRecord | None:
        """The worker's record, or None if the epoch was cancelled before a record existed.

        Raises ``Fallback`` when the job was taken back for cloud. Cancelling the awaiting task asks
        the worker to cancel; the worker still uploads the record of what ran."""
        assert target != CLOUD and spec.epoch_id
        job = self.registry.job(spec.epoch_id) or self.registry.enqueue(spec, target)
        await notify(job.id, "dispatched", {"target": target})
        started = time.monotonic()
        try:
            while True:
                self.registry.expire_leases()
                job = self.registry.job(spec.epoch_id)
                assert job is not None
                if job.cancel_requested and job.status in ("done", "failed", "cancelled"):
                    return await self.sink.load(job.id)
                match job.status:
                    case "done":
                        record = await self.sink.load(job.id)
                        if record is None:
                            raise RuntimeError(f"worker {target!r} finished {job.id} without uploading a record")
                        return record
                    case "cancelled":
                        return await self.sink.load(job.id)
                    case "failed":
                        reason = f"worker {target!r} failed: {job.error}"
                        if self.registry.fallback_to_cloud() and self.registry.take_back(job.id, reason):
                            raise Fallback(reason)
                        raise RuntimeError(reason)
                    case "queued":
                        reason = self.registry.fallback_reason(job, time.monotonic() - started, self.fallback_after_s)
                        if reason and self.registry.fallback_to_cloud() and self.registry.take_back(job.id, reason):
                            raise Fallback(reason)
                    case "leased" | "fallback":
                        pass
                    case other:
                        raise AssertionError(f"unhandled job status {other}")
                await asyncio.sleep(self.poll_s)
        except asyncio.CancelledError:
            self.registry.request_cancel(spec.epoch_id)
            await notify(spec.epoch_id, "cancel_requested", {"target": target})
            return None
