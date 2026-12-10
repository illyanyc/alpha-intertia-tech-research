"""Agent-opened rooms: the open_room action, its guardrails, and rooms inside an epoch. No network."""

import asyncio
import json

import aiosqlite
import pytest
from pydantic import BaseModel, Field

from agentfakes import caps, prices, routing, seeded_store
from chatfakes import PASS, RoomProvider, say, service, speaker_of
from labfakes import lab_client
from research.agents.base import AgentDeps
from research.chat.broker import CLOSED_BY_PI, RoomBroker, RoomRefused, RoomSettings
from research.chat.models import OpenRoom
from research.chat.room import RoomManager, RoomRunner, RoomSpec
from research.chat.sql import open_conversation_store
from research.epoch import EpochRunner, EpochSpec, LocalRecordSink
from research.lab.lean_batch import LeanBatchQueue
from research.models_client import ModelClient, ProviderReply
from research.prompting import PromptContext, PromptLibrary
from research.spend import SpendLedger
from test_lab_pipeline import CASIMIR, MatchGates, lab_script

AGENTS = ["pi", "research", "solver", "review"]
ROOM_PROMPT = "one participant in a group discussion"


async def make(tmp_path, script=lambda *a: PASS, *, gate=None, settings=None, **cap_kw):
    ledger = await SpendLedger(prices(), caps(**cap_kw), tmp_path / "spend.sqlite").open()
    provider = RoomProvider(script, gate=gate)
    svc = await service(tmp_path)
    runner = RoomRunner(ModelClient(ledger, routing(), {"fake": provider}), PromptLibrary(), svc)
    broker = RoomBroker(RoomManager(runner), settings or RoomSettings(participants=AGENTS))
    return broker, provider, svc


def ask(*participants, **kw):
    return OpenRoom(topic=kw.pop("topic", "Does the sign of the energy follow?"), participants=list(participants),
                    reason=kw.pop("reason", "the referee and the solver disagree"), **kw)


async def open_(broker, opener, action, epoch_id="e1", **kw):
    return await broker.open_room(opener, action, epoch_id=epoch_id, source="epoch", **kw)


async def test_open_room_records_who_and_why_and_counts_spend_on_its_own_key(tmp_path):
    broker, provider, svc = await make(tmp_path, lambda who, user, n: say(f"{who} on it") if n == 0 else PASS)
    conv = await open_(broker, "solver", ask("review", max_turns=4))
    assert conv.origin.opened_by == "solver" and conv.origin.source == "epoch" and conv.origin.depth == 0
    assert conv.participants == ["solver", "review"] and conv.epoch_id == "e1"
    assert conv.budget_usd == pytest.approx(0.30) and conv.policy["max_turns"] == 4
    [outcome] = await broker.close_epoch("e1", wait_s=5)
    assert outcome.opened_by == "solver" and outcome.reason == "the referee and the solver disagree"
    assert outcome.stop_reason.startswith("consensus") and outcome.messages == 4
    assert outcome.excerpt[0] == "solver: solver on it"
    thread = await svc.thread(conv.id)
    opened = thread.messages[0]
    assert (opened.kind, opened.sender, opened.recipients) == ("system", "solver", ["review"])
    assert "the referee and the solver disagree" in opened.content
    graph = await svc.graph(ids=[conv.id])
    assert any(e.source == "solver" and e.target == "review" for e in graph.edges)
    budget = await broker.models.ledger.budget(f"room-{conv.id}")
    assert outcome.cost_usd > 0 and budget.epoch_usd_spent == pytest.approx(outcome.cost_usd)
    assert (await broker.models.ledger.totals())["day_usd"] == pytest.approx(outcome.cost_usd)


async def test_allowances_per_agent_pi_and_epoch(tmp_path):
    gate = asyncio.Event()
    settings = RoomSettings(participants=AGENTS, max_concurrent=10, max_per_epoch=3, epoch_pool_usd=10)
    broker, _, _ = await make(tmp_path, gate=gate, settings=settings)
    await open_(broker, "solver", ask("review"))
    with pytest.raises(RoomRefused, match="no rooms left"):
        await open_(broker, "solver", ask("review"))
    assert broker.slots("pi", "e1") == 2
    await open_(broker, "pi", ask("research"))
    assert broker.slots("pi", "e1") == 1
    await open_(broker, "pi", ask("research"))
    assert broker.slots("review", "e1") == 0  # the epoch's three are used
    with pytest.raises(RoomRefused, match="no rooms left"):
        await open_(broker, "review", ask("research"))
    assert broker.slots("solver", "e2") == 1  # another epoch has its own allowance
    assert [r.split(":")[0] for r in broker.refusals("e1")] == ["solver", "review"]
    gate.set()
    await broker.close_epoch("e1", wait_s=5)


async def test_concurrency_pool_and_unknown_agents_are_refused(tmp_path):
    gate = asyncio.Event()
    settings = RoomSettings(participants=AGENTS, max_concurrent=1, per_agent_per_epoch=5, epoch_pool_usd=0.5)
    broker, _, _ = await make(tmp_path, gate=gate, settings=settings)
    with pytest.raises(RoomRefused, match="cannot invite"):
        await open_(broker, "solver", ask("developer"))
    with pytest.raises(RoomRefused, match="may not open"):
        await open_(broker, "developer", ask("solver"))
    with pytest.raises(RoomRefused, match="at least two"):
        await open_(broker, "solver", ask("solver"))
    await open_(broker, "solver", ask("review"))
    with pytest.raises(RoomRefused, match="already running"):
        await open_(broker, "research", ask("review"), epoch_id="e2")
    gate.set()
    await broker.close_epoch("e1", wait_s=5)
    second = await open_(broker, "research", ask("review"))
    assert second.budget_usd == pytest.approx(0.20)  # what is left of the $0.50 pool
    await broker.close_epoch("e1", wait_s=5)
    with pytest.raises(RoomRefused, match="pool"):
        await open_(broker, "review", ask("solver"))


async def test_budget_checks_keep_the_caps(tmp_path):
    broker, provider, _ = await make(tmp_path, settings=RoomSettings(participants=AGENTS, day_headroom_usd=0))
    with pytest.raises(RoomRefused, match="one round costs"):
        await open_(broker, "solver", ask("review", "research", budget_usd=0.01))
    conv = await open_(broker, "solver", ask("review", budget_usd=99))
    assert conv.budget_usd == pytest.approx(0.50)  # max_budget_usd, below the epoch cap
    await broker.close_epoch("e1", wait_s=5)

    broker, _, _ = await make(tmp_path / "tight", epoch_usd=0.2)
    conv = await open_(broker, "solver", ask("review", budget_usd=0.5))
    assert conv.budget_usd == pytest.approx(0.2)  # clamped to the epoch cap
    await broker.close_epoch("e1", wait_s=5)

    broker, _, _ = await make(tmp_path / "day", day_usd=2.7)
    with pytest.raises(RoomRefused, match="today's"):  # $0.30 would leave less than the $2.50 headroom
        await open_(broker, "research", ask("review"))
    broker, _, _ = await make(tmp_path / "month", month_usd=0.1, settings=RoomSettings(participants=AGENTS,
                                                                                         day_headroom_usd=0))
    with pytest.raises(RoomRefused, match="month"):
        await open_(broker, "research", ask("review"))

    off = RoomSettings(participants=AGENTS, enabled=False)
    broker, _, _ = await make(tmp_path / "off", settings=off)
    assert broker.slots("pi", "e1") == 0
    with pytest.raises(RoomRefused, match="off"):
        await open_(broker, "pi", ask("solver"))


async def test_rooms_cannot_spawn_unbounded_rooms(tmp_path):
    def script(who, user, n):
        return say(f"{who} wants more", open_room={"topic": f"side question {n}", "participants": ["research"],
                                                   "reason": "go deeper"})

    settings = RoomSettings(participants=AGENTS, max_concurrent=10, per_agent_per_epoch=10, max_per_epoch=10,
                            epoch_pool_usd=10, default_max_turns=3)
    broker, provider, svc = await make(tmp_path, script, settings=settings)
    root = await open_(broker, "pi", ask("solver"))
    outcomes = await broker.close_epoch("e1", wait_s=10)
    assert len(outcomes) == 2  # the root and one child: depth 1, one child per room
    child = next(o for o in outcomes if o.conversation_id != root.id)
    child_conv = (await svc.thread(child.conversation_id)).conversation
    assert child_conv.origin.depth == 1 and child_conv.origin.parent_conversation_id == root.id
    assert child_conv.origin.source == "room" and child.opened_by == "pi"
    notes = [m.content for m in (await svc.thread(root.id)).messages if m.kind == "system"]
    assert notes[1].startswith(f"Opened room {child.conversation_id}") and "refused" in notes[2]
    child_prompts = [c["system"] for c in provider.calls if c["user"].count("side question")]
    assert child_prompts and all('"open_room"' not in s for s in child_prompts)  # depth 1 is not offered it
    assert '"open_room"' in provider.calls[0]["system"]


async def test_close_epoch_stops_running_rooms_with_the_pi_reason(tmp_path):
    gate = asyncio.Event()
    broker, provider, svc = await make(tmp_path, lambda *a: say("x"), gate=gate)
    conv = await open_(broker, "pi", ask("solver"))
    await provider.started.wait()
    [outcome] = await broker.close_epoch("e1", wait_s=0.05)
    assert outcome.stop_reason == CLOSED_BY_PI
    assert (await svc.thread(conv.id)).conversation.status == "closed" and broker.manager.running() == []
    assert await broker.close_epoch("e1", wait_s=0) == [outcome]  # idempotent


async def test_manual_rooms_are_unchanged_and_ignore_the_limits(tmp_path):
    gate = asyncio.Event()
    broker, _, svc = await make(tmp_path, gate=gate, settings=RoomSettings(participants=AGENTS, max_concurrent=0))
    conv = await broker.manager.start(RoomSpec(title="t", topic="topic text", participants=[
        {"name": "research", "role": "research"}, {"name": "solver", "role": "solver"}]))
    assert conv.origin is None and (await svc.thread(conv.id)).messages == []
    with pytest.raises(RoomRefused, match="already running"):
        await open_(broker, "solver", ask("review"))
    broker.manager.stop(conv.id)
    gate.set()


class Plan(BaseModel):
    answer: str = Field(max_length=100)


async def test_call_json_offers_open_rooms_and_returns_the_base_schema(tmp_path):
    def respond(system, user):
        if ROOM_PROMPT in system:
            return PASS
        if "open_rooms" in user and "minItems" in user:
            return {"answer": "42", "open_rooms": [{"topic": "is it 42?", "participants": ["review"],
                                                    "reason": "check the answer"}]}
        return {"answer": "42"}

    class Both:
        name = "fake"

        def __init__(self):
            self.calls = []

        async def complete(self, *, model, system, user, max_tokens):
            self.calls.append(user)
            return ProviderReply(text=json.dumps(respond(system, user)), input_tokens=10, output_tokens=10)

    ledger = await SpendLedger(prices(), caps(), tmp_path / "spend.sqlite").open()
    provider = Both()
    models = ModelClient(ledger, routing(), {"fake": provider})
    runner = RoomRunner(ModelClient(ledger, routing(), {"fake": provider}), PromptLibrary(), await service(tmp_path))
    broker = RoomBroker(RoomManager(runner), RoomSettings(participants=AGENTS))
    store, _ = await seeded_store()
    deps = AgentDeps(epoch_id="e1", store=store, models=models, prompts=PromptLibrary(), rooms=broker)

    out = await deps.call_json("solver", PromptContext(task="answer"), Plan, rooms_min=1)
    assert type(out) is Plan and out.answer == "42"
    assert '"open_rooms"' in provider.calls[0] and "Agents you can invite: pi ~$" in provider.calls[0]
    [opened] = broker.opened("e1")
    assert broker.slots("solver", "e1") == 0
    out = await deps.call_json("solver", PromptContext(task="answer"), Plan)
    assert "open_rooms" not in provider.calls[-1]  # no allowance left: the schema is the plain one
    await deps.call_json("pi", PromptContext(task="decide"), Plan, allow_rooms=False)
    assert "open_rooms" not in provider.calls[-1]
    [outcome] = await broker.close_epoch("e1", wait_s=5)
    assert outcome.conversation_id == opened and outcome.participants == ["solver", "review"]


async def test_lab_epoch_pi_opens_rooms_and_reads_them_before_its_decision(tmp_path):
    base = lab_script()

    def respond(role, system, user):
        if ROOM_PROMPT in system:
            return PASS if speaker_of(system) == "pi" else say("plates attract; the sign is negative")
        out = base(role, system, user)
        if role == "pi" and "This is the Agenda call" in user:
            assert '"minItems":1' in user  # the PI must open its initial room
            out = {**out, "open_rooms": [{"topic": "What sets the sign of the Casimir energy?",
                                          "participants": ["research", "solver"], "max_turns": 3,
                                          "reason": "agree on the question before the card"}]}
        return out

    store, _ = await seeded_store()
    models, provider = await lab_client(tmp_path, respond)
    rooms = RoomManager(RoomRunner(ModelClient(models.ledger, models.routing, models.providers), PromptLibrary(),
                                   await service(tmp_path)))
    broker = RoomBroker(rooms, RoomSettings(close_wait_seconds=10))
    run = EpochRunner(store=store, models=models, prompts=PromptLibrary(), sink=LocalRecordSink(tmp_path / "state"),
                      scratch_root=tmp_path / "scratch", gates=MatchGates(),
                      lean_queue=LeanBatchQueue(tmp_path / "lean-batch"), rooms=broker)
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR, epoch_id="e-rooms"))
    assert record.outcome == "matched", record.error
    [room] = record.rooms
    assert room.opened_by == "pi" and room.participants == ["pi", "research", "solver"]
    assert room.stop_reason == "max_turns: 3" and room.messages == 3
    decision = next(c for c in provider.calls if c["role"] == "pi" and "Decision call" in c["user"])
    assert "rooms_advisory_not_evidence" in decision["user"] and room.conversation_id in decision["user"]
    assert "open_rooms" not in decision["user"]
    assert record.lab.agenda.question.startswith("What sets")  # the base Agenda, without open_rooms
    saved = json.loads((tmp_path / "state" / "records" / "e-rooms.record.json").read_text())
    assert saved["rooms"][0]["conversation_id"] == room.conversation_id
    assert "open_rooms" not in saved["lab"]["agenda"]


async def test_old_conversation_database_gains_the_origin_column(tmp_path):
    path = tmp_path / "chat.sqlite"
    async with aiosqlite.connect(path) as db:
        await db.execute("CREATE TABLE chat_conversations (id TEXT PRIMARY KEY, kind TEXT NOT NULL, title TEXT "
                         "NOT NULL, topic TEXT NOT NULL, participants TEXT NOT NULL, epoch_id TEXT, status TEXT NOT "
                         "NULL, stop_reason TEXT, policy TEXT, budget_usd DOUBLE PRECISION, created_at TEXT NOT "
                         "NULL, updated_at TEXT NOT NULL, schema_version INTEGER NOT NULL)")
        await db.execute("INSERT INTO chat_conversations VALUES ('r-old', 'room', 'old', '', '[]', NULL, 'closed', "
                         "NULL, NULL, NULL, '2026-12-01T00:00:00+00:00', '2026-12-01T00:00:00+00:00', 1)")
        await db.commit()
    store = await open_conversation_store(None, path)
    old = await store.get_conversation("r-old")
    assert old is not None and old.origin is None
    await store.close()
    store = await open_conversation_store(None, path)  # a second open finds the column and adds nothing
    await store.close()
