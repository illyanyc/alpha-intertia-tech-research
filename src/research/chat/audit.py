"""Send every conversation header and message to the audit writer (``research.audit``).

The writer owns the log; this side can only append. A failed send never fails the conversation: the
record waits in ``pending`` and goes with the next send, and ``reconcile`` (run at API start and by
``research-audit-backfill``) re-sends everything, which the writer skips when it already has it.
Reconcile replays each conversation's JSONL file first, so earlier header versions (open, then
closed) reach the log in order, then the database copy.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from research.audit.writer import request
from research.chat.jsonlog import JsonlConversationLog
from research.chat.models import Conversation, Message
from research.chat.sql import SqlConversationStore, open_conversation_store
from research.config import Settings

log = logging.getLogger("research.chat.audit")

BATCH = 100
MAX_PENDING = 50_000


def item(record: str, model: Conversation | Message) -> dict[str, Any]:
    return {"record": record, "data": model.model_dump(mode="json")}


class AuditResult(BaseModel):
    sent: int = 0
    appended: int = 0
    duplicate: int = 0
    conflict: int = 0
    rejected: int = 0


class AuditSink:
    def __init__(self, socket_path: Path, timeout: float = 10.0) -> None:
        self.socket_path = socket_path
        self.timeout = timeout
        self.pending: list[dict[str, Any]] = []
        self._lock = asyncio.Lock()

    async def _send(self, items: list[dict[str, Any]]) -> AuditResult:
        result = AuditResult()
        for i in range(0, len(items), BATCH):
            batch = items[i:i + BATCH]
            resp = await request(self.socket_path, {"op": "append", "items": batch}, wait_s=self.timeout)
            if not resp.get("ok"):
                raise RuntimeError(f"audit writer refused the batch: {resp.get('error')}")
            result.sent += len(batch)
            for r in resp["results"]:
                status = r.get("status")
                if status in ("appended", "duplicate", "conflict", "rejected"):
                    setattr(result, status, getattr(result, status) + 1)
                if status == "rejected":
                    log.warning("audit writer rejected a record: %s", r.get("error"))
        return result

    async def record(self, record: str, model: Conversation | Message) -> None:
        """Never raises: on failure the record stays pending for the next send or reconcile."""
        async with self._lock:
            self.pending.append(item(record, model))
            try:
                await self._send(self.pending)
                self.pending.clear()
            except Exception:  # noqa: BLE001 - auditing must not change the conversation outcome
                del self.pending[:-MAX_PENDING]
                log.warning("audit writer unreachable; %d records pending", len(self.pending), exc_info=True)

    async def send(self, items: list[dict[str, Any]]) -> AuditResult:
        async with self._lock:
            return await self._send([*self.pending, *items])

    async def status(self, *, fresh: bool = False) -> dict[str, Any]:
        """The writer's status; ``fresh`` makes it recompute the chain first."""
        if fresh:
            await request(self.socket_path, {"op": "verify"}, wait_s=120.0)
        resp = await request(self.socket_path, {"op": "status"}, wait_s=60.0)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error"))
        return resp["status"]


def history(files: JsonlConversationLog) -> list[dict[str, Any]]:
    """Every header version and message in the JSONL files, in file order."""
    out: list[dict[str, Any]] = []
    for cid in files.ids():
        for raw in files.path(cid).read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            row.pop("schema_version", None)
            record = row.pop("record")
            model = Conversation.model_validate(row) if record == "conversation" else Message.model_validate(row)
            out.append(item(record, model))
    return out


async def reconcile(sink: AuditSink, db: SqlConversationStore, files: JsonlConversationLog) -> AuditResult:
    """The JSONL history, then the database rows (the writer skips what it already has)."""
    items = history(files)
    for summary in await db.list_conversations(limit=1_000_000):
        c = summary.conversation
        items.append(item("conversation", c))
        items.extend(item("message", m) for m in await db.messages([c.id]))
    return await sink.send(items)


async def _backfill(socket_path: Path) -> AuditResult:
    settings = Settings.from_env()
    db = await open_conversation_store(settings.chat_db_url.get_secret_value() if settings.chat_db_url else None,
                                       settings.state_dir / "chat.sqlite")
    try:
        return await reconcile(AuditSink(socket_path, timeout=120.0), db,
                               JsonlConversationLog(settings.state_dir / "conversations"))
    finally:
        await db.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="research-audit-backfill",
                                     description="Send every stored conversation to the audit writer (idempotent).")
    parser.add_argument("--socket", type=Path, default=None)
    args = parser.parse_args(argv)
    path = args.socket or Settings.from_env().audit_socket
    if path is None:
        parser.error("set AUDIT_SOCKET or pass --socket")
    print(asyncio.run(_backfill(path)).model_dump_json())
    return 0
