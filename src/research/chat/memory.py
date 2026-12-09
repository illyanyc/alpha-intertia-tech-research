"""Optional: index a closed conversation's summary into the ``agent-memory`` namespace.

Turned on with ``CHAT_MEMORY_INDEX=1``. Rows carry ``kind = "conversation_summary"`` and no
``corpus`` or ``expires_at`` attribute: ``VectorMemory.recent_lessons`` filters on both, so these
rows never come back as lessons. They are found by BM25 over ``text``, as hints, not evidence.
"""

from __future__ import annotations

from typing import Any

from research.chat.models import ConversationThread
from research.models import utcnow
from research.store import Store, read, rows_of

KIND = "conversation_summary"
ATTRIBUTES = ["conversation_id", "conversation_kind", "epoch_id", "title", "participants", "text", "created_at"]


def summarize(thread: ConversationThread, max_chars: int = 1500) -> str:
    """Deterministic summary: no model call, so indexing never spends."""
    c = thread.conversation
    spoke = sorted({m.sender for m in thread.messages})
    last = thread.messages[-1] if thread.messages else None
    parts = [
        f"{c.kind} '{c.title}'" + (f" in epoch {c.epoch_id}" if c.epoch_id else ""),
        f"participants: {', '.join(c.participants or spoke)}",
        f"{len(thread.messages)} messages; stop: {c.stop_reason or c.status}",
    ]
    if c.topic:
        parts.append(f"topic: {' '.join(c.topic.split())[:400]}")
    if last is not None:
        parts.append(f"last ({last.sender}): {' '.join(last.content.split())[:500]}")
    return ". ".join(parts)[:max_chars]


class ConversationMemory:
    def __init__(self, store: Store) -> None:
        self._store = store

    async def index(self, thread: ConversationThread) -> str:
        c = thread.conversation
        row: dict[str, Any] = {
            "id": f"conversation:{c.id}",
            "kind": KIND,
            "conversation_id": c.id,
            "conversation_kind": c.kind,
            "epoch_id": c.epoch_id or "",
            "title": c.title,
            "participants": ",".join(c.participants),
            "text": summarize(thread),
            "created_at": utcnow().isoformat(),
        }
        await self._store.memory_ns().write(
            upsert_rows=[row], schema={"text": {"type": "string", "full_text_search": True}}
        )
        return row["id"]

    async def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        resp = await read(
            self._store.memory_ns(), "query",
            rank_by=("text", "BM25", query), filters=("kind", "Eq", KIND), top_k=limit,
            include_attributes=ATTRIBUTES,
        )
        return [{k: r.get(k) for k in ["id", *ATTRIBUTES]} for r in rows_of(resp)]
