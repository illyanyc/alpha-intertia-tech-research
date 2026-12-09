"""Scripted provider for chat rooms, and a conversation service on a temp dir. No network."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from research.chat.jsonlog import JsonlConversationLog
from research.chat.memory import ConversationMemory
from research.chat.service import ConversationService
from research.chat.sql import SqlConversationStore, SqliteBackend
from research.models_client import ProviderReply
from research.store import Store

SPEAKER = re.compile(r"You are (\S+), one participant")

# (speaker, user prompt, call index for that speaker) -> reply dict or str
Script = Callable[[str, str, int], Any]


def speaker_of(system: str) -> str:
    if "You are the moderator" in system:
        return "moderator"
    match = SPEAKER.search(system)
    if match is None:
        raise AssertionError("not a room prompt")
    return match.group(1)


def message_ids(user: str) -> list[str]:
    return re.findall(r"^\[(m-[0-9a-f]+)\]", user, re.M)


class RoomProvider:
    def __init__(self, script: Script, *, gate: asyncio.Event | None = None) -> None:
        self.name = "fake"
        self.script = script
        self.gate = gate
        self.calls: list[dict[str, Any]] = []
        self.started = asyncio.Event()

    async def complete(self, *, model: str, system: str, user: str, max_tokens: int) -> ProviderReply:
        who = speaker_of(system)
        n = sum(1 for c in self.calls if c["speaker"] == who)
        self.calls.append({"speaker": who, "system": system, "user": user})
        self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        out = self.script(who, user, n)
        return ProviderReply(text=out if isinstance(out, str) else json.dumps(out), input_tokens=100,
                             output_tokens=50)


def say(content: str, **kw: Any) -> dict[str, Any]:
    return {"content": content, "to": [], "reply_to": None, "evidence_ids": [], "pass": False, "done": False, **kw}


PASS = {"content": "", "pass": True}


async def service(tmp: Path, store: Store | None = None) -> ConversationService:
    db = await SqlConversationStore(await SqliteBackend(tmp / "chat.sqlite").open()).open()
    return ConversationService(db, JsonlConversationLog(tmp / "conversations"),
                               ConversationMemory(store) if store is not None else None)
