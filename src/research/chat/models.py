"""Conversation and message records shared by the database, the JSON files, and the API.

A conversation is either a ``room`` (several agents discussing one topic under a turn-taking
policy) or a ``handoff`` (one agent passing a typed stage object to the next inside an epoch).
Messages thread by ``parent_id``; a parent may live in another conversation of the same epoch,
which is how the graph view links handoffs into one ordered chain.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from research.models import utcnow

SCHEMA_VERSION = 1
EXPORT_FORMAT = "research.conversations"
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,159}$")

ConversationKind = Literal["room", "handoff"]
ConversationStatus = Literal["open", "running", "closed"]
MessageKind = Literal["message", "handoff", "moderation", "system"]
RoomSource = Literal["manual", "epoch", "room", "api"]


def new_id(prefix: str) -> str:
    """Time-ordered id (UUIDv7), safe as a file name."""
    return f"{prefix}-{uuid.uuid7().hex}"


def check_id(value: str) -> str:
    if not ID_PATTERN.match(value):
        raise ValueError(f"id {value!r} must match {ID_PATTERN.pattern}")
    return value


class RoomOrigin(BaseModel):
    """Who opened a room and why. ``depth`` is 0 for a room opened by the dashboard, an epoch agent, or
    the API, and the parent's depth plus one for a room opened from inside another room."""

    opened_by: str = Field(min_length=1, max_length=120)
    source: RoomSource = "manual"
    reason: str = Field(default="", max_length=1000)
    parent_conversation_id: str | None = None
    parent_message_id: str | None = None
    depth: int = Field(default=0, ge=0)


class OpenRoom(BaseModel):
    """The open_room action: an agent starts a group discussion with other agents. The room runs beside
    the opener's work; in an epoch, its outcome reaches the PI before the decision."""

    topic: str = Field(min_length=3, max_length=2000, description="The one question the room should settle")
    participants: list[str] = Field(min_length=1, max_length=4, description="Agent roles to invite besides you")
    reason: str = Field(min_length=3, max_length=500, description="Why this needs a discussion now")
    max_turns: int | None = Field(default=None, ge=1, le=60)
    budget_usd: float | None = Field(default=None, gt=0)
    join: bool = Field(default=True, description="Whether you take part yourself")


class RoomOutcome(BaseModel):
    """A closed room, as the epoch that opened it sees it (fed to the PI's decision)."""

    conversation_id: str
    title: str
    opened_by: str
    reason: str
    participants: list[str]
    stop_reason: str | None
    messages: int
    cost_usd: float
    excerpt: list[str] = Field(default_factory=list)


class Conversation(BaseModel):
    id: str
    kind: ConversationKind
    title: str = Field(max_length=300)
    topic: str = Field(default="", max_length=8000)
    participants: list[str] = Field(default_factory=list)
    epoch_id: str | None = None
    status: ConversationStatus = "open"
    stop_reason: str | None = None
    policy: dict[str, Any] | None = None
    budget_usd: float | None = None
    origin: RoomOrigin | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    schema_version: int = SCHEMA_VERSION

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        return check_id(v)


class Message(BaseModel):
    id: str
    conversation_id: str
    seq: int = 0
    parent_id: str | None = None
    sender: str = Field(min_length=1, max_length=120)
    recipients: list[str] = Field(default_factory=list)
    kind: MessageKind = "message"
    content: str = Field(default="", max_length=40_000)
    payload: dict[str, Any] | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    evidence_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)

    @field_validator("id", "conversation_id")
    @classmethod
    def _ids(cls, v: str) -> str:
        return check_id(v)


class ConversationSummary(BaseModel):
    conversation: Conversation
    messages: int
    input_tokens: int
    output_tokens: int
    cost_usd: float


class ConversationThread(BaseModel):
    conversation: Conversation
    messages: list[Message]


class ConversationExport(BaseModel):
    """The versioned JSON document for import and export."""

    format: Literal["research.conversations"] = EXPORT_FORMAT
    schema_version: int = SCHEMA_VERSION
    exported_at: datetime = Field(default_factory=utcnow)
    conversations: list[ConversationThread]

    @field_validator("schema_version")
    @classmethod
    def _known_version(cls, v: int) -> int:
        if v < 1 or v > SCHEMA_VERSION:
            raise ValueError(f"schema_version {v} is not supported (this build reads 1..{SCHEMA_VERSION})")
        return v
