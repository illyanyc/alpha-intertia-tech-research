"""The writer service: the only process that opens the audit log read-write.

Clients speak one JSON object per line over a Unix socket. The protocol has no update or delete:

    {"op": "append", "items": [{"record": "message", "data": {...}}, ...]}
    {"op": "status"}                 cached verification, head, last checkpoint, mirror status
    {"op": "verify"}                 recompute the chain now (at most once per ``VERIFY_MIN_INTERVAL_S``)
    {"op": "checkpoint"}             sign the current head (the nightly export asks for one)

On the droplet systemd owns the socket (``research-audit.socket``, group ``research``, mode 660) and
hands it over at start; the writer runs as ``research-audit`` with no network. Each appended event
records the connecting process's uid (``SO_PEERCRED``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import socket
import struct
import time
from pathlib import Path
from typing import Any

from research.audit.chain import Report, Signer
from research.audit.log import AuditLog, RecordRejected

log = logging.getLogger("research.audit.writer")

MAX_LINE = 16 * 1024 * 1024
MAX_ITEMS = 500
VERIFY_MIN_INTERVAL_S = 30.0
SD_LISTEN_FDS_START = 3


def peer_uid(writer: asyncio.StreamWriter) -> int | None:
    sock = writer.get_extra_info("socket")
    opt = getattr(socket, "SO_PEERCRED", None)
    if sock is None or opt is None:
        return None
    with contextlib.suppress(OSError):
        _pid, uid, _gid = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, opt, struct.calcsize("3i")))
        return uid
    return None


def systemd_socket() -> socket.socket | None:
    if os.environ.get("LISTEN_PID") != str(os.getpid()) or int(os.environ.get("LISTEN_FDS", "0")) < 1:
        return None
    return socket.socket(fileno=SD_LISTEN_FDS_START)


class Writer:
    def __init__(self, audit: AuditLog, signer: Signer, state_dir: Path, *, checkpoint_every: int = 50,
                 checkpoint_interval_s: float = 3600, verify_interval_s: float = 900) -> None:
        self.log = audit
        self.signer = signer
        self.state_dir = state_dir
        self.checkpoint_every = checkpoint_every
        self.checkpoint_interval_s = checkpoint_interval_s
        self.verify_interval_s = verify_interval_s
        self.report: Report | None = None
        self._verified_at = 0.0
        self._lock = asyncio.Lock()
        self._since_checkpoint = 0

    async def verify(self, *, fresh: bool = False) -> Report:
        async with self._lock:
            stale = time.monotonic() - self._verified_at
            if self.report is None or (fresh and stale >= VERIFY_MIN_INTERVAL_S):
                self.report = self.log.verify(self.signer.public_key)
                self._verified_at = time.monotonic()
                if not self.report.ok:
                    log.error("audit chain verification failed: %s", self.report.summary())
            return self.report

    async def checkpoint(self, *, force: bool = False) -> dict[str, Any] | None:
        async with self._lock:
            cp = self.log.checkpoint(self.signer, force=force)
            self._since_checkpoint = 0
        return cp.to_dict() if cp else None

    def mirror_status(self) -> dict[str, Any] | None:
        path = self.state_dir / "mirror-status.json"
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return None

    async def status(self) -> dict[str, Any]:
        report = await self.verify()
        seq, head = self.log.head()
        cps = self.log.checkpoints()
        return {"report": report.to_dict(), "head_seq": seq, "head_hash": head,
                "last_checkpoint": cps[-1].to_dict() if cps else None, "public_key": self.signer.public_key,
                "mirror": self.mirror_status()}

    async def append(self, items: list[Any], uid: int | None) -> list[dict[str, Any]]:
        if not isinstance(items, list) or len(items) > MAX_ITEMS:
            raise RecordRejected(f"items must be a list of at most {MAX_ITEMS}")
        results = []
        async with self._lock:
            for item in items:
                if not isinstance(item, dict):
                    raise RecordRejected("each item must be an object")
                try:
                    res = self.log.append(str(item.get("record")), item.get("data"), uid)
                    results.append(res.to_dict())
                    if res.seq is not None:
                        self._since_checkpoint += 1
                except RecordRejected as exc:
                    results.append({"status": "rejected", "error": str(exc)})
            if self._since_checkpoint >= self.checkpoint_every:
                self.log.checkpoint(self.signer)
                self._since_checkpoint = 0
        return results

    async def handle(self, request: dict[str, Any], uid: int | None) -> dict[str, Any]:
        match request.get("op"):
            case "append":
                return {"ok": True, "results": await self.append(request.get("items"), uid)}
            case "status":
                return {"ok": True, "status": await self.status()}
            case "verify":
                return {"ok": True, "report": (await self.verify(fresh=True)).to_dict()}
            case "checkpoint":
                return {"ok": True, "checkpoint": await self.checkpoint(force=bool(request.get("force")))}
            case other:
                return {"ok": False, "error": f"unknown op {other!r}"}

    async def connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        uid = peer_uid(writer)
        try:
            while line := await reader.readline():
                try:
                    request = json.loads(line)
                    if not isinstance(request, dict):
                        raise ValueError("request must be an object")
                    response = await self.handle(request, uid)
                except (ValueError, RecordRejected) as exc:
                    response = {"ok": False, "error": str(exc)}
                writer.write(json.dumps(response).encode() + b"\n")
                await writer.drain()
        except (ConnectionError, asyncio.LimitOverrunError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(ConnectionError):
                await writer.wait_closed()

    async def background(self) -> None:
        last_checkpoint = time.monotonic()
        while True:
            await asyncio.sleep(min(self.verify_interval_s, self.checkpoint_interval_s, 60))
            try:
                if time.monotonic() - last_checkpoint >= self.checkpoint_interval_s:
                    await self.checkpoint()
                    last_checkpoint = time.monotonic()
                if time.monotonic() - self._verified_at >= self.verify_interval_s:
                    await self.verify(fresh=True)
            except Exception:  # noqa: BLE001 - the loop retries next interval
                log.warning("audit background task failed", exc_info=True)


async def serve(writer: Writer, *, sock: socket.socket | None = None, path: Path | None = None) -> None:
    if sock is None:
        if path is None:
            raise ValueError("a socket or a socket path is required")
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        server = await asyncio.start_unix_server(writer.connection, path=str(path), limit=MAX_LINE)
        os.chmod(path, 0o660)
    else:
        server = await asyncio.start_unix_server(writer.connection, sock=sock, limit=MAX_LINE)
    await writer.verify()
    task = asyncio.create_task(writer.background(), name="audit-background")
    try:
        async with server:
            await server.serve_forever()
    finally:
        task.cancel()


async def request(path: Path, payload: dict[str, Any], wait_s: float = 30.0) -> dict[str, Any]:
    reader, w = await asyncio.wait_for(asyncio.open_unix_connection(str(path), limit=MAX_LINE), wait_s)
    try:
        w.write(json.dumps(payload).encode() + b"\n")
        await w.drain()
        line = await asyncio.wait_for(reader.readline(), wait_s)
    finally:
        w.close()
    if not line:
        raise ConnectionError("audit writer closed the connection")
    return json.loads(line)
