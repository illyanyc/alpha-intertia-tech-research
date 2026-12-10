"""Conversation service: every write goes to the database, the conversation's JSONL file, and (when
configured) the append-only audit log."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from pydantic import BaseModel, SecretStr

from research.chat.audit import AuditSink
from research.chat.graph import ConversationGraph, build_graph
from research.chat.jsonlog import JsonlConversationLog
from research.chat.memory import ConversationMemory
from research.chat.models import (
    Conversation,
    ConversationExport,
    ConversationStatus,
    ConversationSummary,
    ConversationThread,
    Message,
)
from research.chat.sql import SqlConversationStore, open_conversation_store
from research.models import utcnow
from research.store import Store

log = logging.getLogger("research.chat")


class ImportResult(BaseModel):
    conversations: int
    messages_added: int
    messages_skipped: int


class ConversationService:
    def __init__(self, db: SqlConversationStore, files: JsonlConversationLog,
                 memory: ConversationMemory | None = None, audit: AuditSink | None = None) -> None:
        self.db = db
        self.files = files
        self.memory = memory
        self.audit = audit
        self._lock = asyncio.Lock()

    async def close(self) -> None:
        await self.db.close()

    async def save_conversation(self, c: Conversation) -> Conversation:
        c = c.model_copy(update={"updated_at": utcnow()})
        async with self._lock:
            await self.db.upsert_conversation(c)
            await self.files.append_conversation(c)
        if self.audit is not None:
            await self.audit.record("conversation", c)
        return c

    async def post(self, m: Message) -> Message:
        """Assign the next ``seq`` in the conversation, then write the message to both stores."""
        async with self._lock:
            m = m.model_copy(update={"seq": await self.db.next_seq(m.conversation_id)})
            await self.db.insert_message(m)
            await self.files.append_message(m)
        if self.audit is not None:
            await self.audit.record("message", m)
        return m

    async def finish(self, conversation_id: str, status: ConversationStatus, stop_reason: str | None) -> Conversation:
        current = await self.db.get_conversation(conversation_id)
        if current is None:
            raise KeyError(conversation_id)
        c = await self.save_conversation(current.model_copy(update={"status": status, "stop_reason": stop_reason}))
        if self.memory is not None and status == "closed":
            thread = await self.thread(conversation_id)
            try:
                if thread is not None:
                    await self.memory.index(thread)
            except Exception:  # noqa: BLE001 - memory is optional; the conversation is already saved
                log.warning("conversation %s summary not indexed", conversation_id, exc_info=True)
        return c

    async def thread(self, conversation_id: str) -> ConversationThread | None:
        c = await self.db.get_conversation(conversation_id)
        if c is None:
            return None
        return ConversationThread(conversation=c, messages=await self.db.messages([conversation_id]))

    async def summaries(self, *, kind: str | None = None, epoch_id: str | None = None,
                   limit: int = 100) -> list[ConversationSummary]:
        return await self.db.list_conversations(kind=kind, epoch_id=epoch_id, limit=limit)

    async def _select(self, ids: list[str] | None, kind: str | None, epoch_id: str | None,
                      limit: int) -> list[Conversation]:
        if ids:
            found = [await self.db.get_conversation(i) for i in ids]
            return [c for c in found if c is not None]
        return [s.conversation for s in await self.summaries(kind=kind, epoch_id=epoch_id, limit=limit)]

    async def graph(self, *, ids: list[str] | None = None, kind: str | None = None, epoch_id: str | None = None,
                    limit: int = 200) -> ConversationGraph:
        conversations = await self._select(ids, kind, epoch_id, limit)
        return build_graph(conversations, await self.db.messages([c.id for c in conversations]))

    async def export(self, *, ids: list[str] | None = None, kind: str | None = None, epoch_id: str | None = None,
                     limit: int = 500) -> ConversationExport:
        conversations = await self._select(ids, kind, epoch_id, limit)
        messages = await self.db.messages([c.id for c in conversations])
        return ConversationExport(conversations=[
            ConversationThread(conversation=c, messages=sorted(
                (m for m in messages if m.conversation_id == c.id), key=lambda m: m.seq))
            for c in conversations
        ])

    async def import_(self, doc: ConversationExport) -> ImportResult:
        """Idempotent: known message ids are skipped; a clashing ``seq`` is moved to the end."""
        added = skipped = 0
        audited: list[Conversation | Message] = []
        async with self._lock:
            for thread in doc.conversations:
                await self.db.upsert_conversation(thread.conversation)
                audited.append(thread.conversation)
                used = {m.seq for m in await self.db.messages([thread.conversation.id])}
                for m in sorted(thread.messages, key=lambda m: m.seq):
                    if m.conversation_id != thread.conversation.id:
                        raise ValueError(f"message {m.id} belongs to {m.conversation_id}, not {thread.conversation.id}")
                    if await self.db.get_message(m.id) is not None:
                        skipped += 1
                        continue
                    if m.seq <= 0 or m.seq in used:
                        m = m.model_copy(update={"seq": max(used, default=0) + 1})
                    used.add(m.seq)
                    await self.db.insert_message(m)
                    audited.append(m)
                    added += 1
                merged = ConversationThread(conversation=thread.conversation,
                                            messages=await self.db.messages([thread.conversation.id]))
                await self.files.rewrite(merged)
        if self.audit is not None:
            for record in audited:
                await self.audit.record("conversation" if isinstance(record, Conversation) else "message", record)
        return ImportResult(conversations=len(doc.conversations), messages_added=added, messages_skipped=skipped)


async def open_conversation_service(
    db_url: SecretStr | None, state_dir: Path, store: Store | None, *, index_memory: bool = False,
    audit_socket: Path | None = None,
) -> ConversationService:
    db = await open_conversation_store(db_url.get_secret_value() if db_url else None, state_dir / "chat.sqlite")
    memory = ConversationMemory(store) if (index_memory and store is not None) else None
    audit = AuditSink(audit_socket) if audit_socket is not None else None
    return ConversationService(db, JsonlConversationLog(state_dir / "conversations"), memory, audit)
