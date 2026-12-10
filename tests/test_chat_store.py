import re
import sqlite3
from datetime import timedelta
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError

from chatfakes import service
from fakes import FakeTurbopuffer
from research.chat.graph import build_graph
from research.chat.jsonlog import JsonlConversationLog
from research.chat.models import Conversation, ConversationExport, Message, new_id
from research.chat.service import ConversationService, open_conversation_service
from research.chat.sql import PostgresBackend, SqlConversationStore, open_conversation_store, to_dollar_placeholders
from research.memory import VectorMemory
from research.models import utcnow
from research.store import Store


def room(cid: str = "r-1", **kw: Any) -> Conversation:
    return Conversation(id=cid, kind="room", title="Casimir", topic="plates", participants=["research", "solver"], **kw)


def msg(cid: str, sender: str, to: list[str], content: str, parent: str | None = None, **kw: Any) -> Message:
    return Message(id=new_id("m"), conversation_id=cid, sender=sender, recipients=to, content=content,
                   parent_id=parent, **kw)


async def seed(svc: ConversationService) -> list[Message]:
    await svc.save_conversation(room())
    a = await svc.post(msg("r-1", "research", ["solver"], "Ford and Roman bound it.", input_tokens=100,
                           output_tokens=50, cost_usd=0.0002, evidence_ids=["ford1995#0"], model="fake-model"))
    b = await svc.post(msg("r-1", "solver", ["research"], "Then the plates are static.", parent=a.id,
                           cost_usd=0.0003))
    c = await svc.post(msg("r-1", "research", ["solver"], "Back to the first point.", parent=a.id))
    return [a, b, c]


class SqliteOverAsyncpg:
    """An asyncpg-pool-shaped object that runs the ``$n`` SQL on sqlite3, so the Postgres backend's
    placeholder rewrite and the shared SQL are exercised without a server."""

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.seen: list[str] = []
        self.closed = False

    def _sql(self, sql: str) -> str:
        self.seen.append(sql)
        assert "?" not in sql
        return re.sub(r"\$\d+", "?", sql)

    async def execute(self, sql: str, *args: Any) -> str:
        if " ADD COLUMN IF NOT EXISTS " in sql:  # Postgres-only syntax; sqlite3 lacks it
            table, column = re.search(r"ALTER TABLE (\w+) ADD COLUMN IF NOT EXISTS (\w+)", sql).groups()
            if column in {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}:
                self.seen.append(sql)
                return "OK"
            sql = sql.replace(" IF NOT EXISTS", "")
        if args:
            self.conn.execute(self._sql(sql), args)
        else:
            self.conn.executescript(self._sql(sql))
        self.conn.commit()
        return "OK"

    async def fetch(self, sql: str, *args: Any) -> list[sqlite3.Row]:
        return self.conn.execute(self._sql(sql), args).fetchall()

    async def close(self) -> None:
        self.closed = True


async def test_sqlite_and_jsonl_hold_the_same_thread(tmp_path):
    svc = await service(tmp_path)
    a, b, c = await seed(svc)
    assert [m.seq for m in (a, b, c)] == [1, 2, 3]
    thread = await svc.thread("r-1")
    assert [m.id for m in thread.messages] == [a.id, b.id, c.id]
    assert thread.messages[2].parent_id == a.id and thread.messages[0].evidence_ids == ["ford1995#0"]
    await svc.finish("r-1", "closed", "consensus")
    on_disk = JsonlConversationLog(tmp_path / "conversations").read("r-1")
    assert on_disk.conversation.stop_reason == "consensus"  # the last header line wins
    assert on_disk.messages == (await svc.thread("r-1")).messages
    [summary] = await svc.summaries()
    assert summary.messages == 3 and summary.input_tokens == 100 and summary.cost_usd == pytest.approx(0.0005)
    assert (await svc.summaries(kind="handoff")) == []
    await svc.close()


async def test_export_import_round_trip_is_idempotent(tmp_path):
    src = await service(tmp_path / "a")
    await seed(src)
    doc = await src.export()
    assert doc.schema_version == 1 and doc.format == "research.conversations"
    dst = await service(tmp_path / "b")
    first = await dst.import_(ConversationExport.model_validate_json(doc.model_dump_json()))
    assert (first.conversations, first.messages_added, first.messages_skipped) == (1, 3, 0)
    again = await dst.import_(doc)
    assert (again.messages_added, again.messages_skipped) == (0, 3)
    assert (await dst.thread("r-1")).messages == (await src.thread("r-1")).messages
    assert JsonlConversationLog(tmp_path / "b" / "conversations").read("r-1").messages == (
        await dst.thread("r-1")).messages


async def test_import_moves_a_clashing_seq_to_the_end(tmp_path):
    svc = await service(tmp_path)
    await seed(svc)
    stray = msg("r-1", "solver", ["research"], "imported", seq=2)
    doc = ConversationExport(conversations=[{"conversation": room(), "messages": [stray]}])
    assert (await svc.import_(doc)).messages_added == 1
    assert [m.seq for m in (await svc.thread("r-1")).messages] == [1, 2, 3, 4]


def test_export_rejects_unknown_versions_and_bad_ids():
    with pytest.raises(ValidationError):
        ConversationExport.model_validate(
            {"format": "research.conversations", "schema_version": 2, "conversations": []})
    with pytest.raises(ValidationError):
        ConversationExport.model_validate({"format": "other", "schema_version": 1, "conversations": []})
    with pytest.raises(ValidationError):
        Conversation(id="../etc", kind="room", title="x")
    with pytest.raises(ValidationError):
        Message(id="m-1", conversation_id="a/b", sender="research")


def test_jsonl_refuses_a_newer_schema(tmp_path):
    files = JsonlConversationLog(tmp_path)
    tmp_path.joinpath("r-9.jsonl").write_text('{"record": "conversation", "schema_version": 9, "id": "r-9"}\n')
    with pytest.raises(ValueError, match="newer"):
        files.read("r-9")


async def test_postgres_backend_runs_the_same_store(tmp_path):
    pool = SqliteOverAsyncpg()
    db = await SqlConversationStore(PostgresBackend(pool)).open()
    svc = ConversationService(db, JsonlConversationLog(tmp_path / "pg"))
    a, b, c = await seed(svc)
    assert [m.seq for m in (await svc.thread("r-1")).messages] == [1, 2, 3]
    assert (await svc.summaries(kind="room", limit=5))[0].messages == 3
    assert any("$14" in sql for sql in pool.seen)  # conversation upsert binds 14 values
    assert any("ADD COLUMN IF NOT EXISTS origin" in sql for sql in pool.seen)
    await svc.close()
    assert pool.closed


def test_placeholder_rewrite():
    assert to_dollar_placeholders("SELECT ? , ? FROM t WHERE x = ?") == "SELECT $1 , $2 FROM t WHERE x = $3"
    assert to_dollar_placeholders("SELECT 1") == "SELECT 1"


async def test_store_url_selects_the_backend(tmp_path):
    db = await open_conversation_store(f"sqlite:///{tmp_path / 'x.sqlite'}", tmp_path / "default.sqlite")
    await db.close()
    assert (tmp_path / "x.sqlite").exists() and not (tmp_path / "default.sqlite").exists()
    with pytest.raises(ValueError, match="CHAT_DB_URL"):
        await open_conversation_store("mysql://nope", tmp_path / "d.sqlite")
    svc = await open_conversation_service(SecretStr(f"sqlite:///{tmp_path / 'y.sqlite'}"), tmp_path, None)
    assert svc.memory is None
    await svc.close()


def test_graph_lanes_follow_branches():
    t0 = utcnow()
    a = Message(id="m-a", conversation_id="r-1", seq=1, sender="research", recipients=["solver"], content="a",
                created_at=t0)
    b = Message(id="m-b", conversation_id="r-1", seq=2, sender="solver", recipients=["research"], content="b",
                parent_id="m-a", created_at=t0 + timedelta(seconds=1))
    c = Message(id="m-c", conversation_id="r-1", seq=3, sender="research", recipients=["solver"], content="c",
                parent_id="m-a", created_at=t0 + timedelta(seconds=2))
    d = Message(id="m-d", conversation_id="r-1", seq=4, sender="solver", recipients=["research"], content="d",
                parent_id="m-c", created_at=t0 + timedelta(seconds=3))
    g = build_graph([room()], [d, c, b, a])
    assert [f.id for f in g.flow] == ["m-a", "m-b", "m-c", "m-d"]
    assert [f.lane for f in g.flow] == [0, 0, 1, 1] and g.lanes == 2
    edges = {(e.source, e.target): e.count for e in g.edges}
    assert edges == {("research", "solver"): 2, ("solver", "research"): 2}
    assert {n.id: (n.sent, n.received) for n in g.nodes} == {"research": (2, 2), "solver": (2, 2)}


async def test_closed_conversations_are_indexed_as_memory_not_lessons(tmp_path):
    tp = FakeTurbopuffer()
    store = Store(tp, None)
    svc = await service(tmp_path, store)
    await seed(svc)
    await svc.finish("r-1", "closed", "consensus")
    rows = await svc.memory.search("Casimir")
    assert rows and rows[0]["conversation_id"] == "r-1" and "consensus" in rows[0]["text"]
    assert await VectorMemory(store).recent_lessons("negative-energy") == []
