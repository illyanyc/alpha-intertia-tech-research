import pytest

from chatfakes import service
from research.chat.models import Message
from research.epoch import EpochSpec
from test_epoch import CASIMIR, TRAVEL, casimir, refusing, runner


async def chain(svc, epoch_id):
    convs = await svc.summaries(kind="handoff", epoch_id=epoch_id)
    msgs = await svc.db.messages([s.conversation.id for s in convs])
    return sorted(msgs, key=lambda m: (m.created_at, m.seq))


async def test_refused_epoch_records_each_handoff_as_a_conversation(tmp_path):
    run, provider, _ = await runner(tmp_path, refusing)
    run.conversations = svc = await service(tmp_path / "chat")
    record = await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL))
    msgs = await chain(svc, record.epoch_id)
    assert [(m.sender, m.recipients[0]) for m in msgs] == [
        ("research", "solver"), ("solver", "engineering"), ("engineering", "review")]
    assert msgs[0].parent_id is None and all(b.parent_id == a.id for a, b in zip(msgs, msgs[1:], strict=False))
    research_calls = sum(1 for c in provider.calls if c["role"] == "research")
    assert msgs[0].input_tokens == 100 * research_calls
    assert msgs[0].cost_usd == pytest.approx(sum(u.cost_usd for u in record.usage if u.role == "research"))
    assert msgs[0].evidence_ids == sorted(record.pack.hit_ids()) and msgs[0].payload["corpus"] == "quantum"
    assert msgs[1].content.startswith("MechanismCard (refused)") and msgs[2].cost_usd == 0
    summaries = await svc.summaries(epoch_id=record.epoch_id)
    assert {s.conversation.title for s in summaries} == {"research → solver", "solver → engineering",
                                                         "engineering → review"}
    assert all(s.conversation.kind == "handoff" and s.conversation.topic == TRAVEL for s in summaries)


async def test_full_chain_hides_predictions_from_the_modeling_handoff(tmp_path):
    run, _, _ = await runner(tmp_path, casimir)
    run.conversations = svc = await service(tmp_path / "chat")
    record = await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR))
    msgs = await chain(svc, record.epoch_id)
    assert [(m.sender, m.recipients[0]) for m in msgs] == [
        ("research", "solver"), ("solver", "formalizer"), ("formalizer", "lean"), ("lean", "modeling"),
        ("modeling", "engineering"), ("engineering", "review")]
    by_pair = {(m.sender, m.recipients[0]): m for m in msgs}
    assert by_pair[("solver", "formalizer")].payload["predictions"] == {"pressure_pa": -0.0013}
    assert by_pair[("lean", "modeling")].payload["predictions"] == {}
    assert by_pair[("solver", "formalizer")].evidence_ids == ["ford1995#1"]
    graph = await svc.graph(epoch_id=record.epoch_id)
    assert graph.lanes == 1 and len(graph.flow) == 6


async def test_a_recording_failure_does_not_change_the_outcome(tmp_path):
    run, _, _ = await runner(tmp_path, refusing)
    svc = await service(tmp_path / "chat")

    async def broken(m: Message) -> Message:
        raise RuntimeError("disk full")

    svc.post = broken
    run.conversations = svc
    record = await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL))
    assert record.outcome == "refused" and record.error is None
