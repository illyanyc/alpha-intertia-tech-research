"""Audit log: hash chain, append-only storage, writer socket, export, Slack mirror, and the chat hook."""

from __future__ import annotations

import ast
import asyncio
import gzip
import json
import shutil
import sqlite3
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from research.audit.chain import Signer, verify
from research.audit.export import ExportState, FileTarget, S3Target, export, parse_targets, verify_export
from research.audit.log import AuditLog, RecordRejected
from research.audit.slack import (
    ALLOWED_METHODS,
    CLOSE_GRACE_S,
    ForbiddenSlackMethod,
    Mirror,
    MirrorState,
    SlackClient,
    SlackError,
    epoch_channel_name,
    room_channel_name,
)
from research.audit.writer import Writer, request, serve
from research.chat.audit import AuditSink, reconcile
from research.chat.jsonlog import JsonlConversationLog
from research.chat.models import Conversation, Message, RoomOrigin
from research.chat.service import ConversationService
from research.chat.sql import SqlConversationStore, SqliteBackend

AUDIT_SRC = Path(__file__).resolve().parents[1] / "src" / "research" / "audit"


def room(cid: str = "r-0001", status: str = "running", **kw: Any) -> dict[str, Any]:
    c = Conversation(id=cid, kind="room", title="research: Which amplitude bound is checkable?",
                     topic="Which amplitude bound is checkable?", participants=["research", "faculty_reader"],
                     status=status, origin=RoomOrigin(opened_by="pi", source="epoch", reason="Settle the bound"),
                     created_at=datetime(2026, 12, 10, 12, tzinfo=UTC), **kw)
    return c.model_dump(mode="json")


def msg(mid: str, cid: str = "r-0001", content: str = "hello", sender: str = "research",
        seq: int = 1) -> dict[str, Any]:
    return Message(id=mid, conversation_id=cid, sender=sender, content=content, seq=seq, recipients=["pi"],
                   created_at=datetime(2026, 12, 10, 12, 1, tzinfo=UTC)).model_dump(mode="json")


@pytest.fixture
def state(tmp_path: Path) -> Path:
    return tmp_path


def open_log(state: Path) -> AuditLog:
    return AuditLog(state / "log.sqlite", mirror_path=state / "events.jsonl")


def test_append_chains_dedupes_and_records_rewrites(state):
    log = open_log(state)
    assert log.append("conversation", room(), 999).status == "appended"
    assert log.append("message", msg("m-1")).status == "appended"
    assert log.append("message", msg("m-1")).status == "duplicate"
    conflict = log.append("message", msg("m-1", content="edited"))
    assert conflict.status == "conflict"
    assert log.append("conversation", room(status="closed")).status == "appended"
    events = list(log.events())
    assert [e.seq for e in events] == [1, 2, 3, 4]
    assert [e.kind for e in events] == ["conversation", "message", "message_conflict", "conversation"]
    assert events[0].peer_uid == 999 and events[1].prev_hash == events[0].hash
    report = log.verify()
    assert report.ok and report.conflicts == 1 and report.head_seq == 4


def test_rejects_malformed_records(state):
    log = open_log(state)
    for record, data in [("delete", {}), ("message", {"id": "m-1"}), ("conversation", {"id": "../x", "kind": "room"}),
                         ("message", {"id": "m-2", "conversation_id": "r-1", "sender": ""})]:
        with pytest.raises(RecordRejected):
            log.append(record, data)


def test_update_and_delete_are_refused_by_triggers(state):
    log = open_log(state)
    log.append("conversation", room())
    log.checkpoint(Signer.load_or_create(state / "k"))
    db = sqlite3.connect(state / "log.sqlite")
    for sql in ("UPDATE events SET body = '{}'", "DELETE FROM events", "UPDATE checkpoints SET seq = 0",
                "DELETE FROM checkpoints"):
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            db.execute(sql)


def tamper(state: Path, sql: str) -> None:
    db = sqlite3.connect(state / "log.sqlite")
    db.executescript("DROP TRIGGER events_no_update; DROP TRIGGER events_no_delete;" + sql)
    db.commit()


@pytest.mark.parametrize(("sql", "kind"), [
    ("""UPDATE events SET body = '{"id":"m-2","conversation_id":"r-0001","sender":"pi","content":"forged"}'
        WHERE seq = 3;""", "digest"),
    ("DELETE FROM events WHERE seq = 2;", "gap"),
    ("DELETE FROM events WHERE seq = 4;", "truncated"),
])
def test_verify_flags_tampering(state, sql, kind):
    log = open_log(state)
    signer = Signer.load_or_create(state / "keys" / "checkpoint.key")
    log.append("conversation", room())
    for i in range(1, 4):
        log.append("message", msg(f"m-{i}", seq=i))
    log.checkpoint(signer)
    assert log.verify(signer.public_key).ok
    tamper(state, sql)
    report = open_log(state).verify(signer.public_key)
    assert not report.ok
    assert kind in {p.kind for p in report.problems}


def test_rebuilt_chain_fails_against_the_pinned_key_and_the_jsonl_copy(state):
    log = open_log(state)
    real = Signer.load_or_create(state / "real.key")
    log.append("conversation", room())
    log.append("message", msg("m-1"))
    log.checkpoint(real)
    forged_dir = state / "forged"
    forged = AuditLog(forged_dir / "log.sqlite")
    forged.append("conversation", room())
    forged.append("message", msg("m-1", content="rewritten history"))
    forged.checkpoint(Signer.load_or_create(state / "attacker.key"))
    report = verify(forged.events(), forged.checkpoints(), pinned_key=real.public_key,
                    mirror_hashes=log.mirror_hashes())
    kinds = {p.kind for p in report.problems}
    assert "checkpoint_key" in kinds and "mirror" in kinds


def test_checkpoints_are_signed_chained_and_skip_when_idle(state):
    log = open_log(state)
    signer = Signer.load_or_create(state / "k")
    assert log.checkpoint(signer) is None
    log.append("conversation", room())
    first = log.checkpoint(signer)
    assert log.checkpoint(signer) is None
    log.append("message", msg("m-1"))
    second = log.checkpoint(signer)
    assert first and second and second.prev_signature == first.signature
    assert (state / "k").stat().st_mode & 0o777 == 0o600


@pytest.fixture
def sock_dir():
    d = Path(tempfile.mkdtemp(prefix="aud", dir="/tmp"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


async def test_writer_socket_supports_append_status_verify_checkpoint_only(state, sock_dir):
    writer = Writer(open_log(state), Signer.load_or_create(state / "keys" / "checkpoint.key"), state,
                    checkpoint_every=2)
    path = sock_dir / "w.sock"
    task = asyncio.create_task(serve(writer, path=path))
    for _ in range(50):
        if path.exists():
            break
        await asyncio.sleep(0.02)
    try:
        resp = await request(path, {"op": "append", "items": [{"record": "conversation", "data": room()},
                                                               {"record": "message", "data": msg("m-1")},
                                                               {"record": "bogus", "data": {}}]})
        assert [r["status"] for r in resp["results"]] == ["appended", "appended", "rejected"]
        for op in ("update", "delete", "truncate"):
            assert (await request(path, {"op": op}))["ok"] is False
        status = (await request(path, {"op": "status"}))["status"]
        assert status["head_seq"] == 2 and status["last_checkpoint"]["seq"] == 2
        assert (await request(path, {"op": "verify"}))["report"]["ok"]
        sink = AuditSink(path)
        await sink.record("message", Message.model_validate(msg("m-2", seq=2)))
        assert sink.pending == []
    finally:
        task.cancel()


async def test_sink_keeps_records_pending_while_the_writer_is_down(sock_dir):
    sink = AuditSink(sock_dir / "missing.sock", timeout=0.5)
    await sink.record("message", Message.model_validate(msg("m-1")))
    await sink.record("message", Message.model_validate(msg("m-2", seq=2)))
    assert len(sink.pending) == 2


class RecordingSink(AuditSink):
    def __init__(self) -> None:
        super().__init__(Path("/nonexistent"))
        self.records: list[tuple[str, str]] = []

    async def record(self, record, model):  # noqa: ANN001
        self.records.append((record, model.id))


async def test_conversation_service_audits_headers_and_messages(tmp_path):
    db = await SqlConversationStore(await SqliteBackend(tmp_path / "chat.sqlite").open()).open()
    sink = RecordingSink()
    service = ConversationService(db, JsonlConversationLog(tmp_path / "conversations"), audit=sink)
    await service.save_conversation(Conversation.model_validate(room()))
    await service.post(Message.model_validate(msg("m-1")))
    await service.finish("r-0001", "closed", "done")
    assert sink.records == [("conversation", "r-0001"), ("message", "m-1"), ("conversation", "r-0001")]
    await db.close()


async def test_reconcile_replays_history_in_order_and_is_idempotent(tmp_path, sock_dir):
    db = await SqlConversationStore(await SqliteBackend(tmp_path / "chat.sqlite").open()).open()
    files = JsonlConversationLog(tmp_path / "conversations")
    service = ConversationService(db, files)
    await service.save_conversation(Conversation.model_validate(room()))
    await service.post(Message.model_validate(msg("m-1")))
    await service.finish("r-0001", "closed", "done")
    audit_dir = tmp_path / "audit"
    log = open_log(audit_dir)
    writer = Writer(log, Signer.load_or_create(audit_dir / "k"), audit_dir)
    path = sock_dir / "w.sock"
    task = asyncio.create_task(serve(writer, path=path))
    for _ in range(50):
        if path.exists():
            break
        await asyncio.sleep(0.02)
    try:
        first = await reconcile(AuditSink(path), db, files)
        again = await reconcile(AuditSink(path), db, files)
    finally:
        task.cancel()
        await db.close()
    assert first.appended == 3 and again.appended == 0 and again.conflict == 0
    kinds = [(e.kind, e.body.get("status")) for e in log.events()]
    assert kinds == [("conversation", "running"), ("message", None), ("conversation", "closed")]


def test_export_writes_bundles_once_and_verifies_offline(state):
    log = open_log(state)
    signer = Signer.load_or_create(state / "k")
    log.append("conversation", room())
    log.append("message", msg("m-1"))
    out = state / "exports"
    target = FileTarget(out)
    ex_state = ExportState(state / "exports.sqlite")
    day1 = datetime(2026, 12, 10, tzinfo=UTC)
    res = export(log, log.checkpoint(signer), [target], ex_state, now=day1)
    assert res[0].error is None and len(res[0].written) == 2
    log.append("message", msg("m-2", seq=2))
    res = export(log, log.checkpoint(signer), [target], ex_state, now=datetime(2026, 12, 11, tzinfo=UTC))
    assert res[0].written[0].endswith("00000003-00000003.jsonl.gz")
    again = export(log, log.checkpoints()[-1], [target], ex_state, now=datetime(2026, 12, 11, tzinfo=UTC))
    assert again[0].written == []
    for f in out.iterdir():
        assert f.stat().st_mode & 0o777 == 0o440
    with pytest.raises(FileExistsError):
        target.put(next(out.glob("chat-log-*")).name, b"overwrite")
    report = verify_export(out, signer.public_key)
    assert report.ok and report.head_seq == 3
    other = Signer.load_or_create(state / "other")
    assert not verify_export(out, other.public_key).ok


def test_export_verification_catches_an_edited_bundle(state):
    log = open_log(state)
    signer = Signer.load_or_create(state / "k")
    log.append("conversation", room())
    log.append("message", msg("m-1"))
    out = state / "exports"
    export(log, log.checkpoint(signer), [FileTarget(out)], ExportState(state / "x.sqlite"))
    bundle = next(out.glob("chat-log-*"))
    lines = gzip.decompress(bundle.read_bytes()).decode().splitlines()
    ev = json.loads(lines[2])
    ev["body"]["content"] = "forged"
    lines[2] = json.dumps(ev)
    bundle.chmod(0o640)
    bundle.write_bytes(gzip.compress("\n".join(lines).encode()))
    assert {p.kind for p in verify_export(out, signer.public_key).problems} >= {"digest"}


def test_s3_target_sets_object_lock_retention():
    class FakeS3:
        def __init__(self) -> None:
            self.puts: list[dict[str, Any]] = []

        def put_object(self, **kw: Any) -> None:
            self.puts.append(kw)

    s3 = FakeS3()
    target = S3Target("audit-bucket", "/chat/", {"AUDIT_S3_LOCK_MODE": "COMPLIANCE", "AUDIT_S3_LOCK_DAYS": "3650"},
                      client=s3)
    target.put("x.json", b"{}")
    put = s3.puts[0]
    assert put["Key"] == "chat/x.json" and put["ObjectLockMode"] == "COMPLIANCE" and "ContentMD5" in put
    assert put["ObjectLockRetainUntilDate"].year >= datetime.now(UTC).year + 9
    env = {"AUDIT_S3_REGION": "nyc3", "AUDIT_S3_ACCESS_KEY_ID": "id", "AUDIT_S3_SECRET_ACCESS_KEY": "placeholder"}
    assert [t.name for t in parse_targets("file:///a, s3://b/p", env)] == ["file:///a", "s3://b/p/"]
    with pytest.raises(ValueError):
        parse_targets("ftp://x", {})


async def test_slack_client_refuses_edit_and_delete_methods():
    client = SlackClient("xoxb-test")
    for method in ("chat.update", "chat.delete", "chat.deleteScheduledMessage", "conversations.delete",
                   "conversations.rename", "conversations.kick", "files.delete", "admin.conversations.delete"):
        assert method not in ALLOWED_METHODS
        with pytest.raises(ForbiddenSlackMethod):
            await client.call(method, channel="C1", ts="1")
    await client.close()


def test_no_audit_code_names_an_edit_or_delete_method_or_bypasses_the_client():
    forbidden = ("chat.update", "chat.delete", "chat_update", "chat_delete", "conversations.delete",
                 "deleteScheduledMessage")
    for path in AUDIT_SRC.glob("*.py"):
        text = path.read_text()
        for word in forbidden:
            assert word not in text, f"{path.name} mentions {word}"
        if path.name != "slack.py":
            assert "slack.com" not in text


def test_audit_package_imports_only_its_allowed_dependencies():
    allowed_third_party = {"cryptography", "httpx", "websockets", "boto3", "botocore"}
    for path in AUDIT_SRC.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                top = name.split(".")[0]
                if top == "research":
                    assert name.startswith("research.audit"), f"{path.name} imports {name}"
                elif top not in allowed_third_party:
                    assert top in sys.stdlib_module_names or top == "__future__", f"{path.name} imports {name}"


class FakeSlack(SlackClient):
    def __init__(self) -> None:
        super().__init__("xoxb-test", "xapp-test")
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.down = False
        self.n = 0

    async def call(self, method: str, **params: Any) -> dict[str, Any]:
        if method not in ALLOWED_METHODS:
            raise ForbiddenSlackMethod(method)
        if self.down:
            raise SlackError("service_unavailable")
        self.calls.append((method, params))
        if method == "conversations.create":
            self.n += 1
            return {"ok": True, "channel": {"id": f"C{self.n}", "name": params["name"]}}
        return {"ok": True}

    def methods(self) -> list[str]:
        return [m for m, _ in self.calls]


async def test_mirror_creates_private_room_channels_posts_as_agents_and_archives(state):
    log = open_log(state)
    log.append("conversation", room())
    log.append("message", msg("m-1", content="The bound must be checkable <here>", sender="research"))
    log.append("message", msg("m-2", content="Agreed", sender="faculty_reader", seq=2))
    log.append("conversation", room(status="closed", stop_reason="consensus"))
    slack = FakeSlack()
    now = [1_000_000.0]
    mirror = Mirror(AuditLog(state / "log.sqlite", readonly=True), MirrorState(state / "mirror.sqlite"), slack, state,
                    invite=["U04GSK4B9LP"], clock=lambda: now[0])
    await mirror.step()
    creates = [p for m, p in slack.calls if m == "conversations.create"]
    assert all(p["is_private"] for p in creates)
    assert creates[0]["name"] == "room-2026-12-10-which-amplitude-bound-is-checkable-0001"
    topic = next(p for m, p in slack.calls if m == "conversations.setTopic" and p["channel"] == "C1")
    assert "Opened by pi" in topic["topic"] and "research, faculty_reader" in topic["topic"]
    assert "Settle the bound" in topic["topic"]
    posts = [p for m, p in slack.calls if m == "chat.postMessage" and p["channel"] == "C1"]
    agent_posts = [p for p in posts if p["username"] != "Audit log"]
    assert [p["username"] for p in agent_posts] == ["Researcher (research)", "Faculty reader (faculty_reader)"]
    assert "&lt;here&gt;" in agent_posts[0]["text"] and "log #2" in agent_posts[0]["text"]
    assert ("conversations.invite", {"channel": "C1", "users": "U04GSK4B9LP"}) in slack.calls
    assert "conversations.archive" not in slack.methods()
    now[0] += CLOSE_GRACE_S + 5
    mirror.state.db.execute("UPDATE channels SET last_activity = ?, close_requested_at = ?",
                            (now[0] - CLOSE_GRACE_S - 1, now[0] - CLOSE_GRACE_S - 1))
    await mirror.step()
    assert ("conversations.archive", {"channel": "C1"}) in slack.calls
    assert not set(slack.methods()) - ALLOWED_METHODS
    status = json.loads((state / "mirror-status.json").read_text())
    assert status["lag"] == 0


async def test_mirror_retries_through_slack_downtime_without_losing_or_reordering(state):
    log = open_log(state)
    log.append("conversation", room())
    slack = FakeSlack()
    mirror = Mirror(AuditLog(state / "log.sqlite", readonly=True), MirrorState(state / "mirror.sqlite"), slack, state)
    await mirror.step()
    slack.down = True
    for i in range(1, 4):
        log.append("message", msg(f"m-{i}", content=f"message {i}", seq=i))
    delay = await mirror.step()
    assert delay > 0 and mirror.state.cursor == 1
    status = json.loads((state / "mirror-status.json").read_text())
    assert status["failing_seq"] == 2 and status["lag"] == 3
    slack.down = False
    await mirror.step()
    assert mirror.state.cursor == 4
    texts = [p["text"] for m, p in slack.calls if m == "chat.postMessage" and p["username"] != "Audit log"]
    assert [t.split("\n")[0] for t in texts] == ["message 1", "message 2", "message 3"]


async def test_mirror_routes_handoffs_to_one_epoch_channel(state):
    log = open_log(state)
    for sender, recipient in [("pi", "research"), ("research", "validator_card")]:
        cid = f"h-20261210T120000Z-abc123-{sender}-{recipient}"
        log.append("conversation", Conversation(id=cid, kind="handoff", title=f"{sender} → {recipient}",
                                                participants=[sender, recipient], epoch_id="20261210T120000Z-abc123",
                                                status="closed", created_at=datetime(2026, 12, 10, tzinfo=UTC),
                                                ).model_dump(mode="json"))
        log.append("message", msg(f"m-{sender}", cid=cid, sender=sender))
    slack = FakeSlack()
    mirror = Mirror(AuditLog(state / "log.sqlite", readonly=True), MirrorState(state / "mirror.sqlite"), slack, state)
    await mirror.step()
    names = [p["name"] for m, p in slack.calls if m == "conversations.create"]
    assert names == ["epoch-2026-12-10-abc123", "audit-index"]
    assert epoch_channel_name("20261210T120000Z-abc123", None).startswith("epoch-")
    assert len(room_channel_name(room() | {"title": "x" * 300})) <= 80
