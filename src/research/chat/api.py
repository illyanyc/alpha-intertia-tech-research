"""HTTP routes for agent conversations, mounted under ``/chat`` behind the dashboard token.

No ``from __future__ import annotations`` here: FastAPI must resolve the local ``RuntimeDep`` alias.
"""

from collections.abc import Sequence
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from research.chat.broker import RoomRefused, RoomSettings
from research.chat.graph import ConversationGraph
from research.chat.models import (
    ID_PATTERN,
    Conversation,
    ConversationExport,
    ConversationSummary,
    ConversationThread,
    OpenRoom,
    RoomOrigin,
)
from research.chat.room import MAX_EVIDENCE, RoomSpec
from research.chat.service import ImportResult
from research.epoch import EpochRecord
from research.lab.rooms import faculty_room_spec, lab_meeting_spec
from research.runtime import Runtime
from research.spend import SpendError


class StopResponse(BaseModel):
    stopped: bool


class RunningRooms(BaseModel):
    running: list[str]
    limits: RoomSettings | None = None


class AgentRoomRequest(OpenRoom):
    """The open_room action from outside an epoch call: ``opener`` is the agent role that asks."""

    opener: str = Field(min_length=1, max_length=40)
    epoch_id: str | None = None


MANUAL = RoomOrigin(opened_by="dashboard", source="manual", reason="Start room on the Conversations page")


class LabMeetingRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=4000)
    context: str = Field(default="", max_length=8000)
    budget_usd: float = Field(default=0.5, gt=0)


def _runtime(request: Request) -> Runtime:
    rt = request.app.state.runtime
    if rt is None:
        raise HTTPException(503, "conversation runtime is not configured")
    return rt


def _valid_id(value: str) -> str:
    if not ID_PATTERN.match(value):
        raise HTTPException(404, "conversation not found")
    return value


def chat_router(auth: Sequence[Any]) -> APIRouter:
    router = APIRouter(prefix="/chat", dependencies=list(auth))
    RuntimeDep = Annotated[Runtime, Depends(_runtime)]
    epoch_corpus: dict[str, str | None] = {}  # an epoch's corpus never changes

    async def corpus_of(rt: Runtime, c: Conversation) -> str | None:
        """A room records its corpus; otherwise the conversation takes its epoch's corpus (research topic)."""
        if c.policy and c.policy.get("corpus"):
            return c.policy["corpus"]
        if not c.epoch_id:
            return None
        if c.epoch_id not in epoch_corpus:
            record = await rt.sink.load(c.epoch_id) if c.epoch_id.replace("-", "").isalnum() else None
            epoch_corpus[c.epoch_id] = record.spec.corpus if record else None
        return epoch_corpus[c.epoch_id]

    async def in_topic(rt: Runtime, items: list[ConversationSummary], corpus: str | None) -> list[ConversationSummary]:
        if not corpus:
            return items
        return [s for s in items if await corpus_of(rt, s.conversation) == corpus]

    @router.get("/conversations")
    async def list_conversations(rt: RuntimeDep, kind: str | None = None, epoch_id: str | None = None,
                                 limit: int = 100, corpus: str | None = None) -> list[ConversationSummary]:
        """``corpus`` keeps the conversations of one research topic (rooms by their corpus, others by epoch)."""
        items = await rt.conversations.summaries(kind=kind, epoch_id=epoch_id, limit=min(max(limit, 1), 500))
        return await in_topic(rt, items, corpus)

    @router.get("/conversations/{conversation_id}")
    async def get_conversation(conversation_id: str, rt: RuntimeDep) -> ConversationThread:
        thread = await rt.conversations.thread(_valid_id(conversation_id))
        if thread is None:
            raise HTTPException(404, "conversation not found")
        return thread

    @router.get("/graph")
    async def graph(rt: RuntimeDep, conversation_id: Annotated[list[str], Query()] = [],  # noqa: B006
                    kind: str | None = None, epoch_id: str | None = None, limit: int = 200,
                    corpus: str | None = None) -> ConversationGraph:
        ids = [_valid_id(i) for i in conversation_id]
        if corpus and not ids:
            summaries = await rt.conversations.summaries(kind=kind, epoch_id=epoch_id, limit=min(max(limit, 1), 500))
            ids = [s.conversation.id for s in await in_topic(rt, summaries, corpus)]
            if not ids:
                return ConversationGraph(nodes=[], edges=[], flow=[], lanes=0)
        return await rt.conversations.graph(ids=ids or None, kind=kind, epoch_id=epoch_id,
                                            limit=min(max(limit, 1), 500))

    async def load_epoch(rt: Runtime, epoch_id: str) -> EpochRecord:
        record = await rt.sink.load(epoch_id) if epoch_id.replace("-", "").isalnum() else None
        if record is None:
            raise HTTPException(404, "epoch not found")
        return record

    async def start(rt: Runtime, spec: RoomSpec) -> Conversation:
        spec = spec.model_copy(update={"origin": MANUAL})
        try:
            return await rt.rooms.start(spec)
        except SpendError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.post("/rooms")
    async def start_room(spec: RoomSpec, rt: RuntimeDep) -> Conversation:
        if spec.epoch_id and not spec.evidence:
            record = await load_epoch(rt, spec.epoch_id)
            if record.pack is not None:
                spec = spec.model_copy(update={"evidence": record.pack.all_hits()[:MAX_EVIDENCE]})
        return await start(rt, spec)

    @router.post("/rooms/faculty/{epoch_id}")
    async def start_faculty_room(epoch_id: str, rt: RuntimeDep) -> Conversation:
        """The faculty chair and the independent reader discuss a finished epoch. The room is a record;
        the verdict comes from the reviewer process and the runner checks."""
        record = await load_epoch(rt, epoch_id)
        spec = faculty_room_spec(record, budget_usd=rt.models.routing.lab.faculty_hold_usd)
        if record.pack is not None:
            spec = spec.model_copy(update={"evidence": record.pack.all_hits()[:MAX_EVIDENCE]})
        return await start(rt, spec)

    @router.post("/rooms/lab-meeting")
    async def start_lab_meeting(req: LabMeetingRequest, rt: RuntimeDep) -> Conversation:
        """PI, researcher, and both validators on one topic, moderated by the cheap digest role."""
        return await start(rt, lab_meeting_spec(req.topic, budget_usd=req.budget_usd, context=req.context))

    @router.post("/rooms/open")
    async def open_agent_room(req: AgentRoomRequest, rt: RuntimeDep) -> Conversation:
        """An agent opens a room, under the same limits as rooms opened inside epochs and rooms."""
        evidence = []
        if req.epoch_id:
            record = await load_epoch(rt, req.epoch_id)
            evidence = record.pack.all_hits()[:MAX_EVIDENCE] if record.pack else []
        action = OpenRoom.model_validate(req.model_dump(exclude={"opener", "epoch_id"}))
        try:
            return await rt.broker.open_room(req.opener, action, epoch_id=req.epoch_id, source="api",
                                             evidence=evidence)
        except RoomRefused as exc:
            raise HTTPException(409, exc.reason) from exc
        except SpendError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/rooms/running")
    async def running_rooms(rt: RuntimeDep) -> RunningRooms:
        return RunningRooms(running=rt.rooms.running(), limits=rt.broker.settings)

    @router.post("/rooms/{conversation_id}/stop")
    async def stop_room(conversation_id: str, rt: RuntimeDep) -> StopResponse:
        return StopResponse(stopped=rt.rooms.stop(_valid_id(conversation_id)))

    @router.get("/export")
    async def export(rt: RuntimeDep, conversation_id: Annotated[list[str], Query()] = [],  # noqa: B006
                     kind: str | None = None, epoch_id: str | None = None) -> ConversationExport:
        ids = [_valid_id(i) for i in conversation_id]
        return await rt.conversations.export(ids=ids or None, kind=kind, epoch_id=epoch_id)

    @router.post("/import")
    async def import_conversations(doc: ConversationExport, rt: RuntimeDep) -> ImportResult:
        try:
            return await rt.conversations.import_(doc)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/audit")
    async def audit_status(rt: RuntimeDep, fresh: bool = False) -> dict[str, Any]:
        """The audit writer's chain verification (``fresh`` recomputes it now), head, checkpoint and Slack lag."""
        sink = rt.conversations.audit
        if sink is None:
            return {"configured": False}
        try:
            resp = await sink.status(fresh=fresh)
        except Exception as exc:  # noqa: BLE001 - shown on the badge as unreachable
            return {"configured": True, "reachable": False, "error": type(exc).__name__,
                    "pending": len(sink.pending)}
        return {"configured": True, "reachable": True, "pending": len(sink.pending), **resp}

    @router.get("/memory/search")
    async def memory_search(rt: RuntimeDep, q: str, limit: int = 5) -> list[dict[str, Any]]:
        if rt.conversations.memory is None:
            raise HTTPException(503, "conversation memory is off (set CHAT_MEMORY_INDEX=1)")
        return await rt.conversations.memory.search(q, min(max(limit, 1), 20))

    return router
