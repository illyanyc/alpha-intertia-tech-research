import asyncio

import pytest

from agentfakes import caps, prices, routing
from chatfakes import PASS, RoomProvider, message_ids, say, service
from research.chat.room import RoomManager, RoomRunner, RoomSpec
from research.models import Hit
from research.models_client import ModelClient
from research.prompting import PromptLibrary
from research.spend import NotConfirmed, SpendLedger

DUO = [{"name": "research", "role": "research"}, {"name": "solver", "role": "solver"}]


async def make(tmp_path, script, *, confirmed=True, gate=None, **cap_kw):
    ledger = await SpendLedger(prices(confirmed), caps(**cap_kw), tmp_path / "spend.sqlite").open()
    provider = RoomProvider(script, gate=gate)
    svc = await service(tmp_path)
    return RoomRunner(ModelClient(ledger, routing(), {"fake": provider}), PromptLibrary(), svc), provider, svc


async def run(runner, **kw):
    spec = RoomSpec(**{"title": "t", "topic": "Casimir pressure between plates", "participants": DUO, **kw})
    conv = await runner.open(spec)
    return await runner.run(conv, spec), spec


async def test_round_robin_stops_on_consensus_and_records_spend(tmp_path):
    runner, provider, svc = await make(tmp_path, lambda who, user, n: say(f"{who} point {n}") if n == 0 else PASS)
    conv, _ = await run(runner)
    assert conv.status == "closed" and conv.stop_reason.startswith("consensus")
    msgs = (await svc.thread(conv.id)).messages
    assert [m.sender for m in msgs] == ["research", "solver", "research", "solver"]
    assert [m.content for m in msgs[2:]] == ["(pass)", "(pass)"]
    assert msgs[0].recipients == ["solver"] and msgs[1].parent_id == msgs[0].id
    assert all(m.input_tokens == 100 and m.cost_usd > 0 and m.model == "fake-model" for m in msgs)
    budget = await runner.models.ledger.budget(f"room-{conv.id}")
    assert budget.epoch_usd_spent == pytest.approx(sum(m.cost_usd for m in msgs)) and budget.epoch_usd_reserved == 0
    assert "Ford" not in provider.calls[0]["user"] and "HEADER" not in provider.calls[0]["system"]
    assert runner.prompts.header in provider.calls[0]["system"]  # the fixed rules lead every room prompt


async def test_max_turns_and_transcript(tmp_path):
    runner, provider, svc = await make(tmp_path, lambda who, user, n: say(f"{who} says {n}"))
    conv, _ = await run(runner, max_turns=3)
    assert conv.stop_reason == "max_turns: 3"
    assert len((await svc.thread(conv.id)).messages) == 3
    assert "research -> solver: research says 0" in provider.calls[2]["user"]


async def test_room_budget_is_clamped_to_the_epoch_cap_and_stops_before_overspending(tmp_path):
    runner, provider, svc = await make(tmp_path, lambda who, user, n: say("x"), epoch_usd=1.0)
    spec = RoomSpec(title="t", topic="topic text", participants=DUO, budget_usd=50)
    assert (await runner.open(spec)).budget_usd == 1.0
    conv, _ = await run(runner, budget_usd=0.0005)  # below one reservation at max_tokens=1000
    assert conv.stop_reason.startswith("budget") and provider.calls == []
    assert (await svc.thread(conv.id)).messages == []


async def test_spend_cap_stops_the_room(tmp_path):
    runner, provider, _ = await make(tmp_path, lambda who, user, n: say("x"), day_usd=0.001)
    conv, _ = await run(runner)
    assert conv.stop_reason.startswith("budget: day cap") and provider.calls == []


async def test_invented_evidence_is_repaired_and_both_attempts_are_billed(tmp_path):
    def script(who, user, n):
        if who == "research":
            return say("cites", evidence_ids=["made-up#1"]) if n == 0 else say("cites", evidence_ids=["ford1995#0"])
        return PASS

    runner, provider, svc = await make(tmp_path, script)
    hit = Hit(id="ford1995#0", corpus="negative-energy", modality="chunk", score=1.0, title="Ford and Roman",
              citation="10.1103/x", locator="p. 1", quote="Quantum inequalities bound negative energy.")
    conv, _ = await run(runner, evidence=[hit], max_turns=2)
    first = (await svc.thread(conv.id)).messages[0]
    assert first.evidence_ids == ["ford1995#0"] and first.input_tokens == 200
    assert "rejected" in provider.calls[1]["user"] and "ford1995#0" in provider.calls[0]["user"]


async def test_no_evidence_means_no_citations(tmp_path):
    runner, _, _ = await make(tmp_path, lambda who, user, n: say("x", evidence_ids=["a#1"]))
    conv, _ = await run(runner, max_turns=1)
    assert conv.stop_reason.startswith("error: JSONRepairFailed")


async def test_moderator_picks_speakers_and_stops(tmp_path):
    def script(who, user, n):
        if who == "moderator":
            return {"next": "solver", "stop": False, "reason": "solver has not spoken"} if n == 0 else \
                {"next": "", "stop": True, "reason": "settled"}
        return say(f"{who} speaks")

    runner, _, svc = await make(tmp_path, script)
    conv, _ = await run(runner, policy="moderator")
    msgs = (await svc.thread(conv.id)).messages
    assert [(m.sender, m.kind) for m in msgs] == [("moderator", "moderation"), ("solver", "message"),
                                                  ("moderator", "moderation")]
    assert msgs[0].recipients == ["solver"] and conv.stop_reason == "moderator: settled"


async def test_addressed_policy_and_reply_to_branching(tmp_path):
    trio = [*DUO, {"name": "skeptic", "role": "review", "persona": "You doubt everything."}]

    def script(who, user, n):
        if who == "research":
            return say("skeptic, check this", to=["skeptic"])
        if who == "skeptic":
            return say("back to the start", reply_to=message_ids(user)[0])
        return say("solver")

    runner, provider, svc = await make(tmp_path, script)
    conv, _ = await run(runner, participants=trio, policy="addressed", max_turns=2)
    a, b = (await svc.thread(conv.id)).messages
    assert b.sender == "skeptic" and b.parent_id == a.id
    assert "You doubt everything." in provider.calls[1]["system"]


async def test_open_refuses_unknown_routes_and_unconfirmed_prices(tmp_path):
    runner, _, _ = await make(tmp_path, lambda *a: PASS)
    with pytest.raises(ValueError, match="no route"):
        await runner.open(RoomSpec(title="t", topic="topic", participants=[*DUO, {"name": "x", "role": "nope"}]))
    runner, _, _ = await make(tmp_path / "u", lambda *a: PASS, confirmed=False)
    with pytest.raises(NotConfirmed):
        await runner.open(RoomSpec(title="t", topic="topic", participants=DUO))
    with pytest.raises(ValueError, match="reserved"):
        RoomSpec(title="t", topic="topic", participants=[*DUO, {"name": "moderator", "role": "review"}])


async def test_provider_errors_close_the_room(tmp_path):
    def boom(who, user, n):
        raise RuntimeError("provider down")

    runner, _, _ = await make(tmp_path, boom)
    conv, _ = await run(runner)
    assert conv.status == "closed" and "provider down" in conv.stop_reason


async def test_stop_from_the_dashboard(tmp_path):
    gate = asyncio.Event()
    runner, provider, svc = await make(tmp_path, lambda *a: say("x"), gate=gate)
    manager = RoomManager(runner)
    conv = await manager.start(RoomSpec(title="t", topic="topic", participants=DUO))
    await provider.started.wait()
    task = manager.tasks[conv.id]
    assert manager.running() == [conv.id] and manager.stop(conv.id)
    await task
    assert manager.running() == []
    closed = (await svc.thread(conv.id)).conversation
    assert closed.status == "closed" and closed.stop_reason == "stopped from the dashboard"
    assert not manager.stop(conv.id)
