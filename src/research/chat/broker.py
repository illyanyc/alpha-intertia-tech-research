"""Agent-opened rooms: the typed ``open_room`` action and the guardrails around it.

Who opens rooms:
    the PI      its agenda call must open ``pi_initial_min`` rooms (up to ``pi_per_epoch``) when one fits
    any agent   an epoch call may carry ``open_rooms`` (``AgentDeps.call_json`` adds the field)
    a room      a participant's turn may carry ``open_room``, up to ``max_depth`` levels down
    the API     ``POST /chat/rooms/open`` names the opening agent

Every request is checked, in order: rooms enabled, the opener and invitees are listed agents, depth and
children per room, the opener's and the epoch's allowance, concurrent rooms, the epoch's room pool, one
round of turns fitting the room budget, and the day and month caps keeping ``day_headroom_usd`` for the
next epoch. A refusal is logged and returned; it never fails the caller. Spend goes through the room's
own ledger key, so the epoch-cap clamp and the day and month caps apply as for any room.

Before its decision the PI closes the epoch's rooms (``close_epoch``): it waits up to
``close_wait_seconds``, stops what is still running, and reads each room's outcome.
"""

from __future__ import annotations

import asyncio
import logging
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field, create_model

from research.chat.models import Conversation, OpenRoom, RoomOrigin, RoomOutcome, RoomSource
from research.chat.room import MAX_EVIDENCE, Participant, RoomManager, RoomSpec
from research.models import Corpus, Hit
from research.models_client import ModelClient

log = logging.getLogger("research.chat.broker")

CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "rooms.toml"
TURN_INPUT_TOKENS = 4000  # system rules, topic, evidence, and transcript of a typical turn
EXCERPT_MESSAGES = 4
EXCERPT_CHARS = 400
PI = "pi"
CLOSED_BY_PI = "closed by the PI before the epoch decision"


class RoomSettings(BaseModel):
    enabled: bool = True
    participants: list[str] = Field(default_factory=lambda: [
        "pi", "research", "solver", "formalizer", "lean", "modeling", "engineering",
        "validator_card", "validator_work", "review", "faculty_reader"])
    max_concurrent: int = Field(default=3, ge=0)
    max_per_epoch: int = Field(default=4, ge=0)
    per_agent_per_epoch: int = Field(default=1, ge=0)
    pi_per_epoch: int = Field(default=2, ge=0)
    pi_initial_min: int = Field(default=1, ge=0)
    max_depth: int = Field(default=1, ge=0)
    children_per_room: int = Field(default=1, ge=0)
    default_budget_usd: float = Field(default=0.30, gt=0)
    max_budget_usd: float = Field(default=0.50, gt=0)
    epoch_pool_usd: float = Field(default=0.80, ge=0)
    day_headroom_usd: float = Field(default=2.50, ge=0)
    default_max_turns: int = Field(default=6, ge=1, le=60)
    max_turns: int = Field(default=12, ge=1, le=60)
    close_wait_seconds: float = Field(default=300, ge=0)

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> RoomSettings:
        return cls.model_validate(tomllib.loads(path.read_text())) if path.exists() else cls()


class RoomRefused(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(slots=True)
class _Opened:
    conversation_id: str
    opener: str
    reason: str
    budget_usd: float
    depth: int


def _scope(epoch_id: str | None) -> str:
    return epoch_id or f"day:{datetime.now(UTC).date().isoformat()}"


class RoomBroker:
    def __init__(self, manager: RoomManager, settings: RoomSettings | None = None) -> None:
        self.manager = manager
        self.settings = settings or RoomSettings()
        self._lock = asyncio.Lock()
        self._opened: dict[str, list[_Opened]] = {}
        self._children: dict[str, int] = {}
        self._refused: dict[str, list[str]] = {}
        manager.runner.broker = self

    @property
    def models(self) -> ModelClient:
        return self.manager.runner.models

    # ------------------------------------------------------------------ allowance

    def slots(self, opener: str, epoch_id: str | None) -> int:
        """How many more rooms ``opener`` may open in this epoch, before the budget checks."""
        s = self.settings
        if not s.enabled or opener not in s.participants:
            return 0
        opened = self._opened.get(_scope(epoch_id), [])
        allowance = s.pi_per_epoch if opener == PI else s.per_agent_per_epoch
        mine = sum(1 for o in opened if o.opener == opener)
        return max(0, min(allowance - mine, s.max_per_epoch - len(opened)))

    def pool_left(self, epoch_id: str | None) -> float:
        return self.settings.epoch_pool_usd - sum(o.budget_usd for o in self._opened.get(_scope(epoch_id), []))

    def opened(self, epoch_id: str | None) -> list[str]:
        return [o.conversation_id for o in self._opened.get(_scope(epoch_id), [])]

    def refusals(self, epoch_id: str | None) -> list[str]:
        return list(self._refused.get(_scope(epoch_id), []))

    async def turn_usd(self, role: str) -> float:
        """Expected cost of one turn by ``role``: its expected output plus a typical room prompt."""
        route = self.models.routing.agents[role]
        expected = await self.models.expected_output(role, route.model)
        return self.models.ledger.prices.cost(route.model, TURN_INPUT_TOKENS, expected)

    def _invitable(self) -> list[str]:
        return [r for r in self.settings.participants if r in self.models.routing.agents]

    async def action_schema[T: BaseModel](self, schema: type[T], opener: str, epoch_id: str | None,
                                          minimum: int = 0) -> type[T] | None:
        """``schema`` plus an ``open_rooms`` list, or None when ``opener`` may open no room now."""
        n = self.slots(opener, epoch_id)
        budget = min(self.settings.default_budget_usd, self.pool_left(epoch_id))
        if n <= 0 or budget <= 0:
            return None
        s = self.settings
        costs = ", ".join([f"{r} ~${await self.turn_usd(r):.3f}/turn" for r in self._invitable() if r != opener])
        ledger = self.models.ledger
        day_left = ledger.caps.day_usd - (await ledger.totals())["day_usd"] - s.day_headroom_usd
        need = min(minimum, n) if day_left >= budget else 0
        lead = (f"Open at least {need} and at most {n} rooms" if need else
                f"Optional: at most {n} rooms; leave empty unless a discussion with other agents would change the work")
        description = (
            f"{lead}. Each room is a group discussion that runs beside your work; in an epoch its outcome reaches "
            f"the PI before the decision. Rooms are charged per turn: budget_usd defaults to "
            f"${s.default_budget_usd:.2f} (at most ${s.max_budget_usd:.2f}); max_turns defaults to "
            f"{s.default_max_turns} (at most {s.max_turns}). One round of turns must fit the budget. "
            f"Agents you can invite: {costs}."
        )
        field = Field(min_length=need, max_length=n, description=description) if need else \
            Field(default_factory=list, max_length=n, description=description)
        return create_model(schema.__name__, __base__=schema, open_rooms=(list[OpenRoom], field))

    # ------------------------------------------------------------------ open

    async def open_room(
        self, opener: str, action: OpenRoom, *, epoch_id: str | None, source: RoomSource,
        context: str = "", evidence: list[Hit] | None = None,
        parent: Conversation | None = None, parent_message_id: str | None = None, corpus: Corpus | None = None,
    ) -> Conversation:
        """Open a room for ``opener`` or raise ``RoomRefused``. The refusal is recorded either way."""
        scope = _scope(epoch_id)
        async with self._lock:
            try:
                spec = await self._spec(opener, action, epoch_id, source, context, evidence or [], parent,
                                        parent_message_id)
                spec.corpus = corpus
                conversation = await self.manager.start(spec)
            except RoomRefused as exc:
                self._refused.setdefault(scope, []).append(f"{opener}: {exc.reason}"[:500])
                log.info("room request by %s refused: %s", opener, exc.reason)
                raise
            except ValueError as exc:
                self._refused.setdefault(scope, []).append(f"{opener}: {exc}"[:500])
                raise RoomRefused(str(exc)) from exc
            self._opened.setdefault(scope, []).append(_Opened(
                conversation.id, opener, action.reason, conversation.budget_usd or 0.0, spec.origin.depth))
            if parent is not None:
                self._children[parent.id] = self._children.get(parent.id, 0) + 1
            log.info("%s opened room %s (%s): %s", opener, conversation.id, source, action.reason)
            return conversation

    async def _spec(
        self, opener: str, action: OpenRoom, epoch_id: str | None, source: RoomSource, context: str,
        evidence: list[Hit], parent: Conversation | None, parent_message_id: str | None,
    ) -> RoomSpec:
        s = self.settings
        if not s.enabled:
            raise RoomRefused("agent-opened rooms are off (config/rooms.toml)")
        allowed = set(self._invitable())
        if opener not in allowed:
            raise RoomRefused(f"{opener!r} may not open rooms")
        unknown = sorted(set(action.participants) - allowed)
        if unknown:
            raise RoomRefused(f"cannot invite {unknown}; agents: {sorted(allowed)}")
        roles = list(dict.fromkeys(([opener] if action.join else []) +
                                   [r for r in action.participants if r != opener]))
        if len(roles) < 2:
            raise RoomRefused("a room needs at least two participants")
        depth = 0 if parent is None else (parent.origin.depth if parent.origin else 0) + 1
        if depth > s.max_depth:
            raise RoomRefused(f"rooms nest at most {s.max_depth} level(s) deep")
        if parent is not None and self._children.get(parent.id, 0) >= s.children_per_room:
            raise RoomRefused(f"room {parent.id} already opened {s.children_per_room} room(s)")
        if self.slots(opener, epoch_id) <= 0:
            raise RoomRefused(f"{opener} has no rooms left this epoch (per agent {s.per_agent_per_epoch}, "
                              f"PI {s.pi_per_epoch}, epoch {s.max_per_epoch})")
        if len(self.manager.running()) >= s.max_concurrent:
            raise RoomRefused(f"{s.max_concurrent} rooms are already running")

        ledger = self.models.ledger
        budget = min(action.budget_usd or s.default_budget_usd, s.max_budget_usd, self.pool_left(epoch_id),
                     ledger.caps.epoch_usd)
        if budget <= 0:
            raise RoomRefused(f"the epoch's room pool (${s.epoch_pool_usd:.2f}) is spent")
        round_usd = sum([await self.turn_usd(r) for r in roles])
        if round_usd > budget:
            raise RoomRefused(f"one round costs ~${round_usd:.3f}, more than the room's ${budget:.2f}; "
                              "invite fewer or cheaper agents")
        totals = await ledger.totals()
        if totals["day_usd"] + budget + s.day_headroom_usd > ledger.caps.day_usd:
            raise RoomRefused(f"the room would leave less than ${s.day_headroom_usd:.2f} of today's "
                              f"${ledger.caps.day_usd:.2f} cap")
        if totals["month_usd"] + budget > ledger.caps.month_usd:
            raise RoomRefused("the month cap has no room for it")

        origin = RoomOrigin(opened_by=opener, source=source, reason=action.reason,
                            parent_conversation_id=parent.id if parent else None,
                            parent_message_id=parent_message_id, depth=depth)
        return RoomSpec(
            title=f"{opener}: {action.topic}"[:200], topic=action.topic,
            participants=[Participant(name=r, role=r) for r in roles], policy="addressed",
            max_turns=min(action.max_turns or s.default_max_turns, s.max_turns), budget_usd=budget,
            context=context[:8000], epoch_id=epoch_id, evidence=evidence[:MAX_EVIDENCE], origin=origin,
        )

    # ------------------------------------------------------------------ close

    async def close_epoch(self, epoch_id: str, wait_s: float | None = None) -> list[RoomOutcome]:
        """Wait for the epoch's rooms (``close_wait_seconds`` by default), stop the rest, return outcomes."""
        scope = _scope(epoch_id)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (self.settings.close_wait_seconds if wait_s is None else wait_s)
        # Re-read the list each pass: a room may open a sub-room while the PI waits.
        while (running := self._running(scope)) and (left := deadline - loop.time()) > 0:
            await asyncio.wait(running, timeout=left)
        while running := self._running(scope):
            for o in self._opened.get(scope, []):
                self.manager.stop(o.conversation_id, CLOSED_BY_PI)
            await asyncio.gather(*running, return_exceptions=True)
        return [await self._outcome(o) for o in self._opened.get(scope, [])]

    def _running(self, scope: str) -> list[asyncio.Task[Conversation]]:
        return [t for o in self._opened.get(scope, [])
                if (t := self.manager.tasks.get(o.conversation_id)) is not None and not t.done()]

    async def _outcome(self, o: _Opened) -> RoomOutcome:
        conversations = self.manager.runner.conversations
        thread = await conversations.thread(o.conversation_id)
        if thread is None:
            raise KeyError(o.conversation_id)
        c = thread.conversation
        if c.status != "closed":  # cancelled before its first step
            c = await conversations.finish(c.id, "closed", CLOSED_BY_PI)
        talk = [m for m in thread.messages if m.kind == "message"]
        return RoomOutcome(
            conversation_id=c.id, title=c.title, opened_by=o.opener, reason=o.reason, participants=c.participants,
            stop_reason=c.stop_reason, messages=len(talk), cost_usd=round(sum(m.cost_usd for m in thread.messages), 6),
            excerpt=[f"{m.sender}: {' '.join(m.content.split())[:EXCERPT_CHARS]}" for m in talk[-EXCERPT_MESSAGES:]],
        )
