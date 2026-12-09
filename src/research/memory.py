"""Vector memory: the ``agent-memory`` namespace.

Rows are notes agents stored on purpose (one ``Lesson`` per epoch, written only after the epoch
manifest is persisted). Paper search never reads this namespace. Lessons are read back by
filter, newest first, and the prompt labels them as hints, not evidence.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from turbopuffer import BadRequestError

from research.models import Corpus, Lesson, utcnow
from research.store import RETURN_ALL_BUT_VECTOR, Store, read, rows_of

DEFAULT_TTL = timedelta(days=90)


class VectorMemory:
    def __init__(self, store: Store) -> None:
        self._store = store

    async def write_lesson(self, lesson: Lesson) -> str:
        row: dict[str, Any] = {
            "id": f"lesson:{lesson.epoch_id}",
            "epoch_id": lesson.epoch_id,
            "corpus": lesson.corpus,
            "text": lesson.text,
            "prompt_version": lesson.prompt_version,
            "created_at": lesson.created_at.isoformat(),
            "expires_at": lesson.expires_at.isoformat(),
        }
        await self._store.memory_ns().write(
            upsert_rows=[row], schema={"text": {"type": "string", "full_text_search": True}}
        )
        return row["id"]

    async def recent_lessons(self, corpus: Corpus, limit: int = 5, now: datetime | None = None) -> list[Lesson]:
        now = now or utcnow()
        try:
            resp = await read(
                self._store.memory_ns(), "query",
                filters=("And", [("corpus", "Eq", corpus), ("expires_at", "Gte", now.isoformat())]),
                rank_by=("created_at", "desc"),
                top_k=limit,
                exclude_attributes=RETURN_ALL_BUT_VECTOR,
            )
        except BadRequestError:
            # agent-memory can hold other notes (chat memory) before the first lesson exists; Turbopuffer
            # rejects a filter or sort on a column no row has yet. No lessons yet is the right answer.
            return []
        lessons = []
        for r in rows_of(resp):
            if not str(r.get("id", "")).startswith("lesson:"):
                continue
            lessons.append(Lesson(
                epoch_id=r["epoch_id"], corpus=r["corpus"], text=r["text"], prompt_version=int(r["prompt_version"]),
                created_at=datetime.fromisoformat(r["created_at"]), expires_at=datetime.fromisoformat(r["expires_at"]),
            ))
        return lessons


def make_lesson(epoch_id: str, corpus: Corpus, outcome: str, failed: list[str], prompt_version: int) -> Lesson:
    """One lesson per epoch: the reviewer's failed lines plus the outcome."""
    detail = "; ".join(failed) if failed else "no failed checks"
    now = utcnow()
    return Lesson(
        epoch_id=epoch_id, corpus=corpus, text=f"Outcome: {outcome}. Failed checks: {detail}.",
        prompt_version=prompt_version, created_at=now, expires_at=now + DEFAULT_TTL,
    )
