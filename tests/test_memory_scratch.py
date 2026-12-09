from datetime import UTC, datetime, timedelta

from fakes import FakeTurbopuffer
from research.memory import VectorMemory, make_lesson
from research.models import EvidencePack, Lesson
from research.scratch import Scratch
from research.store import Store


async def test_lessons_filtered_by_corpus_and_expiry_newest_first():
    tp = FakeTurbopuffer()
    mem = VectorMemory(Store(tp))
    now = datetime.now(UTC)
    for i, (corpus, age, ttl) in enumerate([("quantum", 3, 30), ("quantum", 1, 30), ("negative-energy", 0, 30),
                                            ("quantum", 0, -1)]):
        created = now - timedelta(days=age)
        await mem.write_lesson(Lesson(epoch_id=f"e{i}", corpus=corpus, text=f"t{i}", prompt_version=1,
                                      created_at=created, expires_at=now + timedelta(days=ttl)))
    got = await mem.recent_lessons("quantum")
    assert [ls.epoch_id for ls in got] == ["e1", "e0"]
    assert "lesson:e2" in tp.namespace("agent-memory").rows
    assert tp.namespace("negative-energy").rows == {}  # never mixed into a corpus


def test_make_lesson():
    ls = make_lesson("e", "quantum", "refused", ["Pack: quote mismatch"], 3)
    assert "refused" in ls.text and "quote mismatch" in ls.text and ls.expires_at > ls.created_at


async def test_scratch_roundtrip_export_and_wipe(tmp_path):
    pack = EvidencePack(corpus="quantum", phenomenon="p", support=[], contradict=[], context=[], gaps=["g"])
    async with Scratch(tmp_path, "e1") as s:
        await s.put_stage("pack", pack)
        await s.add_trace("research", "completion", {"text": "x"})
        await s.set("notebook_path", "nb.ipynb")
        assert (await s.get_stage("pack", EvidencePack)).gaps == ["g"]
        exported = await s.export()
    assert exported["stages"]["pack"]["gaps"] == ["g"]
    assert exported["traces"][0]["role"] == "research"
    assert exported["kv"]["notebook_path"] == "nb.ipynb"
    s.wipe()
    assert not s.path.exists()
