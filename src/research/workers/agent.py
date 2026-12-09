"""The worker process: heartbeat, claim, run one epoch at a time, renew its lease, stream events.

The epoch runs in this process with the same ``EpochRunner`` as cloud, against the remote stand-ins
in ``research.workers.client``, and with this machine's own sandbox (``research-sandbox-worker
--backend sandbox-exec`` on macOS) for the Lean and notebook gates. Outbound HTTPS to the control
plane only; nothing listens here.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from research.epoch import EpochRecord, EpochRunner, Gates, UnconfiguredGates, git_revision
from research.gates import SandboxGates
from research.models_client import Routing
from research.prompting import PromptLibrary
from research.sandbox import LocalDirTransport, SandboxClient
from research.spend import PriceTable
from research.verification import VerificationConfig
from research.workers import system
from research.workers.client import (
    ControlPlane,
    LeaseClient,
    LeaseLost,
    RemoteCitations,
    RemoteConversations,
    RemoteDiscovery,
    RemoteLeanQueue,
    RemoteLedger,
    RemoteMemory,
    RemoteModelClient,
    RemoteRecordSink,
    RemoteStore,
)
from research.workers.models import Heartbeat, Lease, WorkerEvent

log = logging.getLogger("research.workers.agent")
DEFAULT_CONFIG = Path.home() / ".config" / "research" / "worker.json"
EVENT_BATCH = 100


class WorkerConfig(BaseModel):
    """Non-secret settings, written by ``research-worker register``. The token is in the keychain."""

    control_url: str
    name: str
    app_dir: Path
    state_dir: Path
    sandbox_root: Path | None = None
    lean: bool = False
    poll_s: float = 5.0
    heartbeat_s: float = 15.0

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG) -> WorkerConfig:
        return cls.model_validate_json(path.read_text())

    def save(self, path: Path = DEFAULT_CONFIG) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.model_dump(mode="json"), indent=1) + "\n")


def local_gates(cfg: WorkerConfig) -> tuple[Gates, str]:
    if cfg.sandbox_root is None:
        return UnconfiguredGates(), "unconfigured"
    client = SandboxClient(LocalDirTransport(cfg.sandbox_root))
    return SandboxGates(client, cfg.state_dir / "notebooks", verification=VerificationConfig.load()), "sandbox-exec"


class EventPump:
    """Runner events and ``research.*`` log lines, posted to the control plane in batches."""

    def __init__(self, lease: LeaseClient) -> None:
        self.lease = lease
        self.queue: asyncio.Queue[WorkerEvent] = asyncio.Queue()
        self._task = asyncio.create_task(self._pump(), name="worker-events")

    async def observe(self, epoch_id: str, kind: str, payload: dict[str, Any]) -> None:
        self.queue.put_nowait(WorkerEvent(kind=kind, payload=payload))

    async def _pump(self) -> None:
        while True:
            batch = [await self.queue.get()]
            while not self.queue.empty() and len(batch) < EVENT_BATCH:
                batch.append(self.queue.get_nowait())
            try:
                await self.lease.events(batch)
            except LeaseLost:
                return
            except Exception:  # noqa: BLE001 - live events are best effort; the record is what counts
                log.debug("events not delivered", exc_info=True)
            finally:
                for _ in batch:
                    self.queue.task_done()

    async def close(self) -> None:
        if self._task.done():
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.queue.join(), timeout=10)
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task


class EventLogHandler(logging.Handler):
    def __init__(self, pump: EventPump) -> None:
        super().__init__(logging.INFO)
        self.pump = pump
        self.loop = asyncio.get_running_loop()

    def emit(self, record: logging.LogRecord) -> None:
        if not record.name.startswith("research") or record.name.startswith("research.workers"):
            return
        event = WorkerEvent(kind="log", payload={"level": record.levelname, "logger": record.name,
                                                 "message": record.getMessage()[:2000]})
        self.loop.call_soon_threadsafe(self.pump.queue.put_nowait, event)


class WorkerAgent:
    def __init__(self, cfg: WorkerConfig, cp: ControlPlane, *, gates: Gates | None = None,
                 prompts: PromptLibrary | None = None) -> None:
        self.cfg = cfg
        self.cp = cp
        self.gates, self.sandbox = (gates, "injected") if gates is not None else local_gates(cfg)
        self.prompts = prompts or PromptLibrary()
        self.running: str | None = None

    def heartbeat(self) -> Heartbeat:
        return Heartbeat(stats=system.stats(), git_rev=git_revision(self.cfg.app_dir)[:64],
                         platform=system.platform_line(), sandbox=self.sandbox, lean=self.cfg.lean,
                         running=self.running)

    async def _heartbeats(self) -> None:
        while True:
            try:
                await self.cp.heartbeat(self.heartbeat())
            except Exception:  # noqa: BLE001 - the control plane may be restarting; keep trying
                log.warning("heartbeat failed", exc_info=True)
            await asyncio.sleep(self.cfg.heartbeat_s)

    async def run_forever(self, stop: asyncio.Event | None = None) -> None:
        stop = stop or asyncio.Event()
        beats = asyncio.create_task(self._heartbeats(), name="worker-heartbeat")
        try:
            while not stop.is_set():
                try:
                    ran = await self.run_once()
                except Exception:  # noqa: BLE001 - a failed claim is retried after the poll interval
                    log.warning("claim failed", exc_info=True)
                    ran = False
                if not ran:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(stop.wait(), timeout=self.cfg.poll_s)
        finally:
            beats.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await beats

    async def run_once(self) -> bool:
        claim = await self.cp.claim()
        if claim.lease is None:
            return False
        await self.run_lease(claim.lease)
        return True

    async def _renew(self, lease: LeaseClient, every_s: float, task: asyncio.Task[EpochRecord]) -> None:
        cancelled = False
        while not task.done():
            await asyncio.sleep(every_s)
            try:
                renewal = await lease.renew()
            except LeaseLost:
                log.warning("lease lost; stopping the epoch")
                task.cancel()
                return
            except Exception:  # noqa: BLE001 - one missed renewal is fine; the lease covers three
                log.warning("lease renewal failed", exc_info=True)
                continue
            if renewal.cancel and not cancelled:
                log.info("cancel requested from the dashboard")
                cancelled = True
                task.cancel()

    def runner(self, lease: Lease, client: LeaseClient) -> tuple[EpochRunner, RemoteLeanQueue | None]:
        ledger = RemoteLedger(client, PriceTable.model_validate(lease.prices))
        models = RemoteModelClient(client, ledger, Routing.model_validate(lease.routing))
        store = RemoteStore(client, lease.namespaces)
        lean_queue = RemoteLeanQueue(client) if lease.lean_batch else None
        runner = EpochRunner(
            store=store, models=models, prompts=self.prompts,  # type: ignore[arg-type]
            sink=RemoteRecordSink(client, self.cfg.state_dir / "notebooks"),
            scratch_root=self.cfg.state_dir / "scratch", repo_dir=self.cfg.app_dir, gates=self.gates,
            memory=RemoteMemory(client), discovery=RemoteDiscovery(client),  # type: ignore[arg-type]
            conversations=RemoteConversations(client),  # type: ignore[arg-type]
            lean_queue=lean_queue,  # type: ignore[arg-type]
            citations=RemoteCitations(client) if lease.citations else None,  # type: ignore[arg-type]
        )
        return runner, lean_queue

    async def run_lease(self, lease: Lease) -> EpochRecord | None:
        client = self.cp.lease(lease.lease_id)
        epoch_id = lease.spec.epoch_id or ""
        if lease.git_rev != (mine := git_revision(self.cfg.app_dir)):
            log.warning("control plane is at %s, this worker at %s", lease.git_rev[:12], mine[:12])
        runner, lean_queue = self.runner(lease, client)
        pump = EventPump(client)
        runner.observer = pump.observe
        handler = EventLogHandler(pump)
        logging.getLogger().addHandler(handler)
        self.running = epoch_id
        task = asyncio.create_task(runner.run(lease.spec), name=f"epoch-{epoch_id}")
        renew = asyncio.create_task(self._renew(client, max(1.0, lease.lease_s / 3), task), name="lease-renew")
        try:
            record = await task
            if lean_queue is not None:
                await lean_queue.flush()
            await pump.close()
            await client.finish(ok=True)
            log.info("epoch %s finished on this worker: %s", epoch_id, record.outcome)
            return record
        except LeaseLost:
            log.warning("epoch %s: lease lost; the control plane requeues it", epoch_id)
            return None
        except BaseException as exc:
            error = "cancelled" if isinstance(exc, asyncio.CancelledError) else f"{type(exc).__name__}: {exc}"
            log.error("epoch %s failed on this worker: %s", epoch_id, error)
            with contextlib.suppress(Exception):
                await client.finish(ok=False, error=error)
            if isinstance(exc, asyncio.CancelledError) and not task.cancelled():
                raise
            return None
        finally:
            self.running = None
            logging.getLogger().removeHandler(handler)
            renew.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await renew
            await pump.close()
