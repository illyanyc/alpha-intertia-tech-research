"""One JSONL file per conversation under ``state/conversations``.

Each line is ``{"record": "conversation" | "message", "schema_version": 1, ...}``. Conversation
lines are appended again whenever the header changes (status, stop reason); the last one wins.
The file is the portable copy; the database is the queryable one. Both are written on every change.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from research.chat.models import SCHEMA_VERSION, Conversation, ConversationThread, Message, check_id


class JsonlConversationLog:
    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, conversation_id: str) -> Path:
        return self.root / f"{check_id(conversation_id)}.jsonl"

    @staticmethod
    def _line(record: str, model: Conversation | Message) -> str:
        return json.dumps({"record": record, "schema_version": SCHEMA_VERSION, **model.model_dump(mode="json")}) + "\n"

    def _append_sync(self, conversation_id: str, text: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.path(conversation_id).open("a", encoding="utf-8") as fh:
            fh.write(text)

    async def append_conversation(self, c: Conversation) -> None:
        await asyncio.to_thread(self._append_sync, c.id, self._line("conversation", c))

    async def append_message(self, m: Message) -> None:
        await asyncio.to_thread(self._append_sync, m.conversation_id, self._line("message", m))

    async def rewrite(self, thread: ConversationThread) -> None:
        text = self._line("conversation", thread.conversation) + "".join(
            self._line("message", m) for m in thread.messages
        )

        def write() -> None:
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = self.path(thread.conversation.id).with_suffix(".jsonl.tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(self.path(thread.conversation.id))

        await asyncio.to_thread(write)

    def read(self, conversation_id: str) -> ConversationThread | None:
        path = self.path(conversation_id)
        if not path.exists():
            return None
        conversation: Conversation | None = None
        messages: dict[str, Message] = {}
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            version = row.pop("schema_version", SCHEMA_VERSION)
            if version > SCHEMA_VERSION:
                raise ValueError(f"{path.name}: schema_version {version} is newer than this build")
            match row.pop("record"):
                case "conversation":
                    conversation = Conversation.model_validate(row)
                case "message":
                    msg = Message.model_validate(row)
                    messages[msg.id] = msg
                case other:
                    raise ValueError(f"{path.name}: unknown record {other!r}")
        if conversation is None:
            raise ValueError(f"{path.name}: no conversation header")
        return ConversationThread(conversation=conversation, messages=sorted(messages.values(), key=lambda m: m.seq))

    def ids(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.jsonl")) if self.root.exists() else []
