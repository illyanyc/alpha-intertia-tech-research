"""Group chat rooms: several agents discuss one topic under a turn-taking policy.

Policies:
    round_robin  participants speak in order
    addressed    the first participant named in the last message's ``to`` speaks next, else round robin
    moderator    a moderator call picks the next speaker each turn, or stops the room

Stop conditions, whichever comes first: ``max_turns``; the room budget; a full round in which every
participant passed or said done (``stop_on_consensus``); the moderator stopping; a spend cap; an
error; or a stop from the dashboard.

Spend: every call goes through the shared ``SpendLedger`` under the ledger key ``room-{id}``, so
the epoch cap applies per room and the day and month caps apply across rooms and epochs. The room
budget is clamped to the epoch cap and passed to the ledger as this key's cap, so each call's
``max_tokens`` is clamped to fit it; a room stops before a call whose expected cost would not
fit. Rooms use their own trace-free ``ModelClient`` so a room running beside an epoch never lands
in that epoch's trace.

Agent-opened rooms: with a ``RoomBroker`` attached, a participant's turn may carry ``open_room`` to
start a sub-room, within the broker's limits (``research.chat.broker``). A room opened by an agent
starts with a system message from its opener giving the reason, so the thread and graph show who
opened it and why.

Citations: with a citation agent attached, every ``room_batch_messages`` new messages (and the rest
when the room closes) are checked against the room's evidence. The report is advisory; a room's
messages never count as an epoch artifact.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from research.chat.models import Conversation, Message, OpenRoom, RoomOrigin, new_id
from research.chat.service import ConversationService
from research.library_tools import Library, ReadCall, SearchCall
from research.models import Corpus, Hit
from research.models_client import Completion, JSONRepairFailed, ModelClient, parse_json
from research.prompting import PromptLibrary
from research.spend import SpendError, estimate_tokens

if TYPE_CHECKING:
    from research.chat.broker import RoomBroker
    from research.citations.agent import CitationAgent
    from research.store import Store

log = logging.getLogger("research.chat.room")

TurnPolicy = Literal["round_robin", "addressed", "moderator"]
MODERATOR = "moderator"
TRANSCRIPT_MESSAGES = 40
TRANSCRIPT_CHARS = 1500
MAX_EVIDENCE = 40  # per room: search and read results join Evidence up to this many hits

ROLE_PERSONAS: dict[str, str] = {
    "research": "You are the research agent. You speak from retrieved evidence and point out gaps.",
    "solver": "You are the solver. You look for a physical mechanism or say why none is supported.",
    "formalizer": "You are the formalizer. You ask which claims are pure mathematics and how they would be stated.",
    "lean": "You are the Lean prover. You judge whether a stated claim is provable as written.",
    "modeling": "You are the modeling agent. You ask what can be computed from stated inputs and with which library.",
    "engineering": "You are the engineering agent. You ask what could be built at the stated scale, and refuse more.",
    "review": "You are the faculty chair. You check the discussion against the rules and name what fails.",
    "pi": "You are the PI. You decide what the lab works on next and whether a line continues or stops.",
    "validator_card": "You are Validator A. You referee the mechanism card against the evidence.",
    "validator_work": "You are Validator B. You referee the notebook and the product path against the checks.",
    "faculty_reader": "You are the independent faculty reader. You author nothing and question every approval.",
    "chat_digest": "You are an undergraduate. You summarize what was said, briefly, without adding claims.",
}

ROOM_SEARCH_K = 6
ROOM_MAX_SEARCHES = 6  # searches and reads together, per room

ROOM_RULES = """You are {name}, one participant in a group discussion between research agents.
{persona}

Participants: {participants}.

Rules for this room:
- Speak only for yourself, in at most a few short paragraphs.
- Cite evidence only by the ids listed under Evidence. Never invent a paper, a DOI, a number, or an id.
  If there is no Evidence section, evidence_ids must be empty.
- Address other participants by name in "to"; leave "to" empty to address everyone.
- "reply_to" is the id of the message you answer, or null to continue the thread.
- If you have nothing to add, set "pass" to true. Set "done" to true when you think the topic is settled.

Return only JSON: {{"content": str, "to": [names], "reply_to": str | null, "evidence_ids": [ids],
"pass": bool, "done": bool, "search": str | null, "read": str | null}}"""

SEARCH_RULE = """
- If the room needs evidence it does not have, add "search": str (a short query) to search the library: every
  paper namespace, {corpus} first. The hits are added under Evidence for the following turns. Search before you
  call something missing. To read a paper itself, add "read": str (a paper id, or any evidence id from it): its
  stored full text (or its abstract, if that is all we hold) is added under Evidence, chunk by chunk.
  At most {left} more search(es) or read(s) in this room."""

OPEN_ROOM_RULE = """
- To take a side question to a separate discussion with other agents, add "open_room": {{"topic": str,
  "participants": [agent roles], "reason": str, "max_turns": int}}. Rooms cost money; open one only if
  it would change this discussion. Agents: {agents}. Leave "open_room" out otherwise."""

MODERATOR_RULES = """You are the moderator of a group discussion between research agents. You do not
argue the topic. Each turn you pick who speaks next, so that open disagreements get answered and nobody
dominates. Stop the room when the topic is settled, the discussion is going in circles, or it drifts
off topic.

Participants: {participants}.

Return only JSON: {{"next": one participant name, "stop": bool, "reason": short str}}"""


class Participant(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")
    role: str = Field(min_length=1, max_length=40, description="Routing key in config/models.toml")
    persona: str | None = Field(default=None, max_length=2000)


class RoomSpec(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    topic: str = Field(min_length=3, max_length=4000)
    participants: list[Participant] = Field(min_length=2, max_length=8)
    policy: TurnPolicy = "round_robin"
    moderator_role: str = "review"
    max_turns: int = Field(default=12, ge=1, le=60)
    budget_usd: float = Field(default=0.5, gt=0)
    stop_on_consensus: bool = True
    context: str = Field(default="", max_length=8000)
    epoch_id: str | None = None
    corpus: Corpus | None = None  # set: participants may search it (``search`` on a turn)
    evidence: list[Hit] = Field(default_factory=list, max_length=MAX_EVIDENCE)
    evidence_ids: list[str] = Field(default_factory=list, max_length=200)
    origin: RoomOrigin | None = None

    @model_validator(mode="after")
    def _names(self) -> RoomSpec:
        names = [p.name.lower() for p in self.participants]
        if len(set(names)) != len(names):
            raise ValueError("participant names must be unique")
        if MODERATOR in names:
            raise ValueError(f"{MODERATOR!r} is reserved")
        return self

    def allowed_evidence(self) -> set[str]:
        return set(self.evidence_ids) | {h.id for h in self.evidence}


class TurnReply(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    content: str = Field(default="", max_length=6000)
    to: list[str] = Field(default_factory=list)
    reply_to: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    passed: bool = Field(default=False, alias="pass")
    done: bool = False
    open_room: OpenRoom | None = None
    search: str | None = Field(default=None, max_length=300)
    read: str | None = Field(default=None, max_length=300)

    @field_validator("to", "evidence_ids", mode="before")
    @classmethod
    def _none_is_empty(cls, v: object) -> object:
        return [] if v is None else v


class ModeratorReply(BaseModel):
    next: str
    stop: bool = False
    reason: str = Field(default="", max_length=1000)


class RoomStopped(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Spent(BaseModel):
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class RoomRunner:
    def __init__(self, models: ModelClient, prompts: PromptLibrary, conversations: ConversationService,
                 citations: CitationAgent | None = None, store: Store | None = None) -> None:
        self.models = models
        self.prompts = prompts
        self.conversations = conversations
        self.citations = citations
        self.store = store
        self._broker: weakref.ref[RoomBroker] | None = None
        self._searches: dict[int, int] = {}

    @property
    def broker(self) -> RoomBroker | None:
        return self._broker() if self._broker is not None else None

    @broker.setter
    def broker(self, broker: RoomBroker | None) -> None:
        # Weak: the broker owns the manager that owns this runner, and a cycle would keep the runtime's
        # database connections (and their non-daemon threads) alive until a full GC.
        self._broker = weakref.ref(broker) if broker is not None else None

    def check_routes(self, spec: RoomSpec) -> None:
        roles = {p.role for p in spec.participants} | ({spec.moderator_role} if spec.policy == "moderator" else set())
        unknown = sorted(r for r in roles if r not in self.models.routing.agents)
        if unknown:
            raise ValueError(f"no route in config/models.toml for {unknown}")

    def room_budget(self, spec: RoomSpec) -> float:
        return min(spec.budget_usd, self.models.ledger.caps.epoch_usd)

    async def open(self, spec: RoomSpec) -> Conversation:
        self.check_routes(spec)
        self.models.ledger.check_confirmed()
        conversation = await self.conversations.save_conversation(Conversation(
            id=new_id("r"), kind="room", title=spec.title, topic=spec.topic,
            participants=[p.name for p in spec.participants], epoch_id=spec.epoch_id, status="running",
            budget_usd=self.room_budget(spec), origin=spec.origin,
            policy=spec.model_dump(mode="json", include={"policy", "moderator_role", "max_turns", "stop_on_consensus",
                                                         "participants", "evidence_ids", "corpus"}),
        ))
        origin = spec.origin
        if origin is not None and origin.source != "manual":
            await self.conversations.post(Message(
                id=new_id("m"), conversation_id=conversation.id, parent_id=origin.parent_message_id,
                sender=origin.opened_by, recipients=[p.name for p in spec.participants if p.name != origin.opened_by],
                kind="system", content=f"Opened this room ({origin.source}): {origin.reason}",
                payload=origin.model_dump(mode="json"),
            ))
        return conversation

    # ------------------------------------------------------------------ prompts

    def _participants_line(self, spec: RoomSpec) -> str:
        return ", ".join(f"{p.name} ({p.role})" for p in spec.participants)

    def _can_open(self, spec: RoomSpec) -> bool:
        depth = spec.origin.depth if spec.origin else 0
        return self.broker is not None and self.broker.settings.enabled and depth < self.broker.settings.max_depth

    def _system(self, spec: RoomSpec, who: Participant) -> str:
        persona = who.persona or ROLE_PERSONAS.get(who.role, f"You speak as the {who.role} agent.")
        rules = ROOM_RULES.format(name=who.name, persona=persona, participants=self._participants_line(spec))
        if self._can_open(spec) and self.broker is not None:
            rules += OPEN_ROOM_RULE.format(agents=", ".join(self.broker.settings.participants))
        if (left := self._searches_left(spec)) > 0:
            rules += SEARCH_RULE.format(corpus=spec.corpus or "every namespace", left=left)
        return f"{self.prompts.header}\n\n" + rules

    def _searches_left(self, spec: RoomSpec) -> int:
        if self.store is None:
            return 0
        return ROOM_MAX_SEARCHES - self._searches.get(id(spec), 0)

    async def _search(self, conversation: Conversation, spec: RoomSpec, who: Participant, query: str,
                      asked: Message) -> None:
        """Run a participant's search and add the new hits to the room's evidence (outside the transcript)."""
        assert self.store is not None
        self._searches[id(spec)] = self._searches.get(id(spec), 0) + 1
        try:
            hits = await Library(self.store).search(SearchCall(query=query, k=ROOM_SEARCH_K), spec.corpus)
            new = self._add_evidence(spec, hits)
            content = (f"search {query!r}: {len(new)} new hit(s) added to Evidence: {', '.join(h.id for h in new)}"
                       if new else f"search {query!r}: no new hits")[:2000]
        except Exception as exc:  # noqa: BLE001 - a failed search never stops the room
            content = f"search {query!r} failed: {type(exc).__name__}"[:2000]
        await self.conversations.post(Message(
            id=new_id("m"), conversation_id=conversation.id, parent_id=asked.id, sender=who.name, recipients=[],
            kind="system", content=content, payload={"search": query},
        ))

    @staticmethod
    def _add_evidence(spec: RoomSpec, hits: list[Hit]) -> list[Hit]:
        have = {h.id for h in spec.evidence}
        new = [h for h in hits if h.id not in have][:max(0, MAX_EVIDENCE - len(spec.evidence))]
        spec.evidence.extend(new)
        return new

    async def _read(self, conversation: Conversation, spec: RoomSpec, who: Participant, paper_id: str,
                    asked: Message) -> None:
        """A participant's read: the paper's stored text (first part) or abstract joins the room's Evidence."""
        assert self.store is not None
        self._searches[id(spec)] = self._searches.get(id(spec), 0) + 1
        try:
            paper, hits = await Library(self.store).read(ReadCall(id=paper_id))
            if paper is None:
                content = f"read {paper_id!r}: no such paper in any namespace"
            else:
                new = self._add_evidence(spec, hits)
                kind = paper.kind.replace("_", " ")
                content = (f"read {paper.id} ({paper.corpus}, {kind}, part 1 of {paper.parts}): "
                           f"{len(new)} chunk(s) added to Evidence")
        except Exception as exc:  # noqa: BLE001 - a failed read never stops the room
            content = f"read {paper_id!r} failed: {type(exc).__name__}"
        await self.conversations.post(Message(
            id=new_id("m"), conversation_id=conversation.id, parent_id=asked.id, sender=who.name, recipients=[],
            kind="system", content=content[:2000], payload={"read": paper_id},
        ))

    def _moderator_system(self, spec: RoomSpec) -> str:
        return f"{self.prompts.header}\n\n" + MODERATOR_RULES.format(participants=self._participants_line(spec))

    @staticmethod
    def _transcript(messages: list[Message]) -> str:
        lines = []
        for m in messages[-TRANSCRIPT_MESSAGES:]:
            to = ", ".join(m.recipients) or "all"
            cites = f" [evidence: {', '.join(m.evidence_ids)}]" if m.evidence_ids else ""
            lines.append(f"[{m.id}] {m.sender} -> {to}: {m.content[:TRANSCRIPT_CHARS]}{cites}")
        return "\n".join(lines) or "(no messages yet)"

    def _user(self, spec: RoomSpec, budget: float, spent: float, messages: list[Message], ask: str) -> str:
        parts = [f"Room spent ${spent:.4f} of ${budget:.2f}. If the next call would exceed it, the room stops.",
                 f"Topic:\n{spec.topic}"]
        if spec.context:
            parts.append(f"Context:\n{spec.context}")
        if spec.evidence or spec.evidence_ids:
            lines = [h.model_dump_json(include={"id", "title", "citation", "locator", "quote"}) for h in spec.evidence]
            lines += [i for i in spec.evidence_ids if i not in {h.id for h in spec.evidence}]
            parts.append("Evidence (the only ids you may cite):\n" + "\n".join(lines))
        parts.append(f"Transcript:\n{self._transcript(messages)}")
        parts.append(ask)
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ calls

    async def _call[T: BaseModel](
        self, ledger_key: str, role: str, system: str, user: str, schema: type[T],
        validate: Callable[[T], None], budget: float, spent: float,
    ) -> tuple[T, _Spent]:
        """Reserve-checked call with JSON repair. Returns the reply and what every attempt cost."""
        route = self.models.routing.agents[role]
        used = _Spent(model=route.model)
        prompt = user
        retries = self.models.routing.retry("json_repair", 2)
        last_error = ""
        expected = await self.models.expected_output(role, route.model)
        for attempt in range(1, retries + 2):
            reserve = self.models.ledger.prices.cost(
                route.model, estimate_tokens(system) + estimate_tokens(prompt), expected)
            if spent + used.cost_usd + reserve > budget + 1e-12:
                raise RoomStopped(f"budget: room ${budget:.2f} would be exceeded")
            completion: Completion = await self.models.complete(ledger_key, role, system, prompt, attempt=attempt,
                                                                epoch_cap=budget)
            used.input_tokens += completion.input_tokens
            used.output_tokens += completion.output_tokens
            used.cost_usd += completion.cost_usd
            try:
                obj = schema.model_validate(parse_json(completion.text))
                validate(obj)
                return obj, used
            except (ValueError, ValidationError) as exc:
                last_error = str(exc)[:1500]
                prompt = f"{user}\n\nYour previous reply was rejected:\n{last_error}\nReturn only JSON."
        raise JSONRepairFailed(f"{role}: {schema.__name__} invalid after {retries + 1} attempts: {last_error}")

    @staticmethod
    def _check_turn(reply: TurnReply, who: Participant, spec: RoomSpec, messages: list[Message]) -> None:
        names = {p.name for p in spec.participants}
        bad_to = [n for n in reply.to if n not in names or n == who.name]
        if bad_to:
            raise ValueError(f"'to' must name other participants: {bad_to}")
        if reply.reply_to is not None and reply.reply_to not in {m.id for m in messages}:
            raise ValueError(f"reply_to {reply.reply_to!r} is not a message id in the transcript")
        unknown = sorted(set(reply.evidence_ids) - spec.allowed_evidence())
        if unknown:
            raise ValueError(f"evidence_ids not in the room's evidence: {unknown[:5]}")
        if not reply.passed and not reply.content.strip() and not reply.search and not reply.read:
            raise ValueError("content is empty; set pass to true if you have nothing to add")

    @staticmethod
    def _check_moderator(reply: ModeratorReply, spec: RoomSpec) -> None:
        names = sorted(p.name for p in spec.participants)
        if not reply.stop and reply.next not in names:
            raise ValueError(f"next must be one of {names}")

    # ------------------------------------------------------------------ loop

    def _next_speaker(self, spec: RoomSpec, turn: int, messages: list[Message]) -> Participant:
        by_name = {p.name: p for p in spec.participants}
        if spec.policy == "addressed" and messages:
            last = messages[-1]
            broadcast = len(last.recipients) >= len(spec.participants) - 1
            addressed = [n for n in last.recipients if n in by_name and n != last.sender]
            if addressed and not broadcast:
                return by_name[addressed[0]]
        return spec.participants[turn % len(spec.participants)]

    async def run(self, conversation: Conversation, spec: RoomSpec) -> Conversation:
        ledger_key = f"room-{conversation.id}"
        budget = conversation.budget_usd or self.room_budget(spec)
        by_name = {p.name: p for p in spec.participants}
        messages: list[Message] = []
        spent = 0.0
        quiet: set[str] = set()
        reason = f"max_turns: {spec.max_turns}"
        unchecked: list[Message] = []

        async def check_citations() -> None:
            if self.citations is None or not unchecked:
                return
            batch = list(unchecked)
            unchecked.clear()
            await self.citations.check_messages(conversation.id, batch, allowed=spec.allowed_evidence(),
                                                hits={h.id: h for h in spec.evidence}, epoch_id=spec.epoch_id)
            await self.citations.db.set_cursor(f"room:{conversation.id}", str(max(m.seq for m in batch)))

        async def post(msg: Message) -> None:
            messages.append(await self.conversations.post(msg))
            if msg.kind == "message" and self.citations is not None:
                unchecked.append(messages[-1])
                if len(unchecked) >= self.citations.settings.room_batch_messages:
                    await check_citations()

        try:
            for turn in range(spec.max_turns):
                who = self._next_speaker(spec, turn, messages)
                if spec.policy == "moderator":
                    mod, used = await self._call(
                        ledger_key, spec.moderator_role, self._moderator_system(spec),
                        self._user(spec, budget, spent, messages, "Pick who speaks next, or stop."),
                        ModeratorReply, lambda r: self._check_moderator(r, spec), budget, spent,
                    )
                    spent += used.cost_usd
                    await post(self._message(conversation.id, messages, MODERATOR, [mod.next] if not mod.stop else [],
                                             mod.reason or f"next: {mod.next}", "moderation", used))
                    if mod.stop:
                        reason = f"moderator: {mod.reason or 'stopped'}"
                        break
                    who = by_name[mod.next]
                reply, used = await self._call(
                    ledger_key, who.role, self._system(spec, who),
                    self._user(spec, budget, spent, messages, f"It is your turn, {who.name}."),
                    TurnReply, lambda r, who=who: self._check_turn(r, who, spec, messages), budget, spent,
                )
                spent += used.cost_usd
                recipients = reply.to or [p.name for p in spec.participants if p.name != who.name]
                await post(self._message(conversation.id, messages, who.name, recipients,
                                         reply.content.strip() or "(pass)", "message", used,
                                         parent=reply.reply_to, evidence=reply.evidence_ids))
                if reply.open_room is not None and self._can_open(spec):
                    await self._sub_room(conversation, spec, who, reply.open_room, messages[-1])
                if (reply.search or reply.read) and self._searches_left(spec) > 0:
                    if reply.search:
                        await self._search(conversation, spec, who, reply.search.strip(), messages[-1])
                    if reply.read and self._searches_left(spec) > 0:
                        await self._read(conversation, spec, who, reply.read.strip(), messages[-1])
                    quiet.discard(who.name)
                    continue
                if reply.passed or reply.done:
                    quiet.add(who.name)
                else:
                    quiet.clear()
                if spec.stop_on_consensus and quiet >= set(by_name):
                    reason = "consensus: every participant passed or said done"
                    break
        except RoomStopped as exc:
            reason = exc.reason
        except SpendError as exc:
            reason = f"budget: {exc}"
        except asyncio.CancelledError as exc:
            reason = str(exc.args[0]) if exc.args and exc.args[0] else "stopped from the dashboard"
        except Exception as exc:  # noqa: BLE001 - the room record must capture any failure
            log.warning("room %s failed", conversation.id, exc_info=True)
            reason = f"error: {type(exc).__name__}: {exc}"[:1000]
        try:
            await check_citations()
        except Exception:  # noqa: BLE001 - closing the room matters more than its last citation batch
            log.warning("final citation batch for room %s failed", conversation.id, exc_info=True)
        return await self.conversations.finish(conversation.id, "closed", reason)

    async def _sub_room(self, conversation: Conversation, spec: RoomSpec, who: Participant, action: OpenRoom,
                        asked: Message) -> None:
        """Open the room a turn asked for, and record the result in this room (outside the transcript)."""
        assert self.broker is not None
        try:
            child = await self.broker.open_room(
                who.role, action, epoch_id=spec.epoch_id, source="room", context=spec.context,
                evidence=spec.evidence, parent=conversation, parent_message_id=asked.id, corpus=spec.corpus)
            content = f"Opened room {child.id}: {action.topic}"[:2000]
        except Exception as exc:  # noqa: BLE001 - a refused or failed sub-room never stops this room
            content = f"Room request refused: {getattr(exc, 'reason', exc)}"[:2000]
        await self.conversations.post(Message(
            id=new_id("m"), conversation_id=conversation.id, parent_id=asked.id, sender=who.name, recipients=[],
            kind="system", content=content, payload={"open_room": action.model_dump(mode="json")},
        ))

    @staticmethod
    def _message(conversation_id: str, messages: list[Message], sender: str, recipients: list[str], content: str,
                 kind: Literal["message", "moderation"], used: _Spent, *, parent: str | None = None,
                 evidence: list[str] | None = None) -> Message:
        return Message(
            id=new_id("m"), conversation_id=conversation_id,
            parent_id=parent or (messages[-1].id if messages else None), sender=sender, recipients=recipients,
            kind=kind, content=content, model=used.model, input_tokens=used.input_tokens,
            output_tokens=used.output_tokens, cost_usd=round(used.cost_usd, 6), evidence_ids=evidence or [],
        )


class RoomManager:
    """Runs rooms as asyncio tasks. Stopping a room cancels its task; the record is still closed."""

    def __init__(self, runner: RoomRunner) -> None:
        self.runner = runner
        self.tasks: dict[str, asyncio.Task[Conversation]] = {}

    async def start(self, spec: RoomSpec) -> Conversation:
        conversation = await self.runner.open(spec)
        task = asyncio.create_task(self.runner.run(conversation, spec), name=f"room-{conversation.id}")
        self.tasks[conversation.id] = task
        task.add_done_callback(lambda _t, cid=conversation.id: self.tasks.pop(cid, None))
        return conversation

    def stop(self, conversation_id: str, reason: str | None = None) -> bool:
        """``reason`` becomes the room's stop reason (default: stopped from the dashboard)."""
        task = self.tasks.get(conversation_id)
        if task is None or task.done():
            return False
        task.cancel(reason)
        return True

    def running(self) -> list[str]:
        return sorted(self.tasks)

    async def stop_all(self) -> None:
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
