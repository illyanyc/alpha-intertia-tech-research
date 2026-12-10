"""Slack mirror of the audit log: one private channel per room, one per epoch's handoffs.

The mirror reads the log (read-only) in order and keeps its cursor in ``mirror.sqlite``. An event is
delivered or the cursor does not move: while Slack is down or a token is missing the mirror retries
the same event with backoff, so nothing is lost and order is kept. Every attempt is recorded in the
``failures`` table and in ``mirror-status.json`` (shown by the dashboard badge).

The client only calls the methods in ``ALLOWED_METHODS``. It never edits or deletes a message and
never deletes a channel: closed rooms are archived. Socket Mode (outbound websocket, no public port)
serves the ``/audit`` slash command, which answers with a fresh chain verification.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import websockets

from research.audit.chain import Event, canonical, digest, utcnow
from research.audit.log import AuditLog

log = logging.getLogger("research.audit.slack")

SLACK_API = "https://slack.com/api/"
ALLOWED_METHODS = frozenset({
    "auth.test", "chat.postMessage", "conversations.create", "conversations.setTopic",
    "conversations.setPurpose", "conversations.invite", "conversations.archive", "apps.connections.open",
})
TRANSIENT = frozenset({"ratelimited", "internal_error", "fatal_error", "service_unavailable", "request_timeout",
                       "not_authed", "invalid_auth", "token_revoked", "token_expired", "account_inactive",
                       "missing_scope", "not_configured", "http_error"})
GONE = frozenset({"is_archived", "channel_not_found", "not_in_channel"})
MAX_PERMANENT_ATTEMPTS = 8
CHUNK = 3500
CLOSE_GRACE_S = 600
EPOCH_IDLE_S = 12 * 3600
INDEX_KEY = "index"

ROLE_NAMES = {
    "pi": "Principal Investigator", "research": "Researcher", "solver": "Solver", "formalizer": "Formalizer",
    "lean": "Lean prover", "modeling": "Modeler", "engineering": "Engineer", "validator_card": "Validator (card)",
    "validator_work": "Validator (work)", "review": "Reviewer", "faculty_reader": "Faculty reader",
    "faculty": "Faculty chair", "faculty_chair": "Faculty chair", "citation": "Citation checker",
    "moderator": "Moderator", "digest": "Moderator", "system": "System", "dashboard": "Dashboard",
}
ROLE_ICONS = {"pi": ":microscope:", "research": ":books:", "validator_card": ":mag:", "validator_work": ":mag:",
              "review": ":memo:", "faculty_reader": ":classical_building:", "faculty": ":classical_building:",
              "lean": ":triangular_ruler:", "modeling": ":chart_with_upwards_trend:", "system": ":gear:"}


class ForbiddenSlackMethod(RuntimeError):
    pass


class SlackError(RuntimeError):
    def __init__(self, error: str, retry_after: float | None = None) -> None:
        super().__init__(error)
        self.error = error
        self.retry_after = retry_after


class SlackClient:
    def __init__(self, bot_token: str | None, app_token: str | None = None,
                 http: httpx.AsyncClient | None = None) -> None:
        self._bot = bot_token
        self._app = app_token
        self._http = http or httpx.AsyncClient(timeout=30)

    @property
    def configured(self) -> bool:
        return bool(self._bot)

    @property
    def socket_mode(self) -> bool:
        return bool(self._app)

    async def call(self, method: str, **params: Any) -> dict[str, Any]:
        if method not in ALLOWED_METHODS:
            raise ForbiddenSlackMethod(f"the audit mirror may not call {method}")
        token = self._app if method == "apps.connections.open" else self._bot
        if not token:
            raise SlackError("not_configured")
        try:
            resp = await self._http.post(SLACK_API + method, json=params,
                                         headers={"Authorization": f"Bearer {token}",
                                                  "Content-Type": "application/json; charset=utf-8"})
        except httpx.HTTPError as exc:
            raise SlackError("http_error") from exc
        if resp.status_code == 429:
            raise SlackError("ratelimited", float(resp.headers.get("Retry-After", "5")))
        if resp.status_code >= 500:
            raise SlackError("service_unavailable")
        data = resp.json()
        if not data.get("ok"):
            raise SlackError(str(data.get("error", "unknown_error")))
        return data

    async def close(self) -> None:
        await self._http.aclose()


def escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def slug(text: str, n: int) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:n].rstrip("-") or "untitled"


def day(iso: str | None) -> str:
    return (iso or utcnow())[:10]


def room_channel_name(conv: dict[str, Any]) -> str:
    title = re.sub(r"^[a-z_]+:\s*", "", conv.get("title") or "")
    return f"room-{day(conv.get('created_at'))}-{slug(title, 48)}-{conv['id'][-4:]}"[:80]


def epoch_channel_name(epoch_id: str, created_at: str | None) -> str:
    return f"epoch-{day(created_at)}-{slug(epoch_id.split('-')[-1], 20)}"[:80]


def room_topic(conv: dict[str, Any]) -> str:
    origin = conv.get("origin") or {}
    reason = " ".join((origin.get("reason") or conv.get("topic") or "").split())
    text = (f"Opened by {origin.get('opened_by', 'unknown')} · Participants: {', '.join(conv.get('participants', []))}"
            f" · Reason: {reason}")
    return text[:250]


def display(sender: str) -> str:
    return f"{ROLE_NAMES.get(sender, sender.replace('_', ' ').title())} ({sender})"[:80]


def format_message(msg: dict[str, Any], ev: Event) -> list[str]:
    """The message body in chunks, then one metadata line that ties the post to its log event."""
    content = escape(msg.get("content") or "") or "_(empty)_"
    chunks = [content[i:i + CHUNK] for i in range(0, len(content), CHUNK)]
    if len(chunks) > 1:
        chunks = [f"{c}\n_(part {i}/{len(chunks)})_" for i, c in enumerate(chunks, start=1)]
    meta = [msg.get("kind", "message"), f"#{msg.get('seq', 0)}"]
    if msg.get("recipients"):
        meta.append("to " + ", ".join(msg["recipients"]))
    if msg.get("model"):
        meta.append(msg["model"])
    if msg.get("cost_usd"):
        meta.append(f"${float(msg['cost_usd']):.4f}")
    meta.append((msg.get("created_at") or "")[:19].replace("T", " ") + " UTC")
    if msg.get("payload"):
        meta.append(f"payload {len(canonical(msg['payload']))} B sha256 {digest(msg['payload'])[:12]}")
    meta.append(f"log #{ev.seq} {ev.hash[:12]}")
    chunks[-1] += "\n_" + escape(" · ".join(meta)) + "_"
    return chunks


MIRROR_SCHEMA = """
CREATE TABLE IF NOT EXISTS cursor (id INTEGER PRIMARY KEY CHECK (id = 1), seq INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS channels (
    key TEXT PRIMARY KEY, channel_id TEXT NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL,
    created_at REAL NOT NULL, last_activity REAL NOT NULL, close_requested_at REAL, archived_at REAL
);
CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, kind TEXT NOT NULL, epoch_id TEXT, header TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS failures (
    seq INTEGER PRIMARY KEY, attempts INTEGER NOT NULL, last_error TEXT NOT NULL, first_at REAL NOT NULL,
    last_at REAL NOT NULL, resolved TEXT
);
"""


class MirrorState:
    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(MIRROR_SCHEMA)
        self.db.execute("INSERT OR IGNORE INTO cursor (id, seq) VALUES (1, 0)")

    @property
    def cursor(self) -> int:
        return int(self.db.execute("SELECT seq FROM cursor").fetchone()[0])

    def advance(self, seq: int) -> None:
        self.db.execute("UPDATE cursor SET seq = ? WHERE id = 1", (seq,))

    def channel(self, key: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM channels WHERE key = ?", (key,)).fetchone()

    def add_channel(self, key: str, channel_id: str, name: str, kind: str) -> None:
        now = time.time()
        self.db.execute("INSERT INTO channels (key, channel_id, name, kind, created_at, last_activity) "
                        "VALUES (?, ?, ?, ?, ?, ?)", (key, channel_id, name, kind, now, now))

    def touch(self, key: str) -> None:
        self.db.execute("UPDATE channels SET last_activity = ? WHERE key = ?", (time.time(), key))

    def request_close(self, key: str) -> None:
        self.db.execute("UPDATE channels SET close_requested_at = COALESCE(close_requested_at, ?) WHERE key = ?",
                        (time.time(), key))

    def mark_archived(self, key: str) -> None:
        self.db.execute("UPDATE channels SET archived_at = ? WHERE key = ?", (time.time(), key))

    def due_for_archive(self, now: float) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM channels WHERE archived_at IS NULL AND kind != 'index' AND ("
            "(close_requested_at IS NOT NULL AND last_activity < ? AND close_requested_at < ?) "
            "OR (kind = 'epoch' AND last_activity < ?))",
            (now - CLOSE_GRACE_S, now - CLOSE_GRACE_S, now - EPOCH_IDLE_S)).fetchall()

    def remember(self, conv: dict[str, Any]) -> None:
        self.db.execute("INSERT INTO conversations (id, kind, epoch_id, header) VALUES (?, ?, ?, ?) "
                        "ON CONFLICT (id) DO UPDATE SET header = excluded.header",
                        (conv["id"], conv["kind"], conv.get("epoch_id"), json.dumps(conv)))

    def conversation(self, cid: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT header FROM conversations WHERE id = ?", (cid,)).fetchone()
        return json.loads(row[0]) if row else None

    def fail(self, seq: int, error: str) -> int:
        now = time.time()
        self.db.execute("INSERT INTO failures (seq, attempts, last_error, first_at, last_at) VALUES (?, 1, ?, ?, ?) "
                        "ON CONFLICT (seq) DO UPDATE SET attempts = attempts + 1, last_error = excluded.last_error, "
                        "last_at = excluded.last_at", (seq, error, now, now))
        return int(self.db.execute("SELECT attempts FROM failures WHERE seq = ?", (seq,)).fetchone()[0])

    def resolve(self, seq: int, how: str) -> None:
        self.db.execute("UPDATE failures SET resolved = ? WHERE seq = ? AND resolved IS NULL", (how, seq))

    def open_failure(self) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM failures WHERE resolved IS NULL ORDER BY seq LIMIT 1").fetchone()


class Mirror:
    def __init__(self, audit: AuditLog, state: MirrorState, slack: SlackClient, state_dir: Path, *,
                 invite: list[str] | None = None, poll_s: float = 2.0,
                 clock: Callable[[], float] = time.time) -> None:
        self.log = audit
        self.state = state
        self.slack = slack
        self.state_dir = state_dir
        self.invite = invite or []
        self.poll_s = poll_s
        self.clock = clock
        self.socket_state = "off"
        self.last_alert_ok: bool | None = None

    async def _create(self, key: str, name: str, kind: str, topic: str = "", purpose: str = "") -> str:
        for attempt in range(1, 10):
            candidate = name if attempt == 1 else f"{name[:76]}-{attempt}"
            try:
                created = await self.slack.call("conversations.create", name=candidate, is_private=True)
                break
            except SlackError as exc:
                if exc.error != "name_taken":
                    raise
        else:
            raise SlackError("name_taken")
        cid = created["channel"]["id"]
        self.state.add_channel(key, cid, candidate, kind)
        if topic:
            await self._quiet("conversations.setTopic", channel=cid, topic=topic[:250])
        if purpose:
            await self._quiet("conversations.setPurpose", channel=cid, purpose=purpose[:250])
        if self.invite:
            await self._quiet("conversations.invite", channel=cid, users=",".join(self.invite))
        if kind != "index":
            await self.post(INDEX_KEY, f"New {kind} channel <#{cid}>: {escape(purpose or topic)[:300]}")
        return cid

    async def _quiet(self, method: str, **params: Any) -> None:
        """Channel cosmetics and invites: a refusal is logged, not retried."""
        try:
            await self.slack.call(method, **params)
        except SlackError as exc:
            if exc.error in TRANSIENT:
                raise
            log.warning("%s refused: %s", method, exc.error)

    async def channel_id(self, key: str) -> str:
        row = self.state.channel(key)
        if row is not None:
            return row["channel_id"]
        if key == INDEX_KEY:
            return await self._create(INDEX_KEY, "audit-index", "index", "Audit mirror: new channels, integrity alerts",
                                      "Index of mirrored agent conversations and audit-log integrity alerts")
        raise KeyError(key)

    async def post(self, key: str, text: str, *, username: str = "Audit log", icon: str = ":lock:") -> None:
        channel = await self.channel_id(key)
        await self.slack.call("chat.postMessage", channel=channel, text=text, username=username, icon_emoji=icon,
                              unfurl_links=False, unfurl_media=False)
        self.state.touch(key)

    async def ensure_room(self, conv: dict[str, Any]) -> str:
        key = f"room:{conv['id']}"
        if self.state.channel(key) is None:
            purpose = " ".join((conv.get("topic") or conv.get("title") or "").split())
            await self._create(key, room_channel_name(conv), "room", room_topic(conv), purpose)
            origin = conv.get("origin") or {}
            await self.post(key, f"*Room opened* by {escape(origin.get('opened_by', 'unknown'))} "
                                 f"({escape(origin.get('source', 'manual'))}) on {day(conv.get('created_at'))}.\n"
                                 f"*Question:* {escape(conv.get('topic') or conv.get('title') or '')[:2500]}\n"
                                 f"*Reason:* {escape(origin.get('reason') or '-')[:1000]}\n"
                                 f"*Participants:* {escape(', '.join(conv.get('participants', [])))}")
        return key

    async def ensure_epoch(self, conv: dict[str, Any]) -> str:
        epoch = conv.get("epoch_id") or "none"
        key = f"epoch:{epoch}"
        if self.state.channel(key) is None:
            topic = f"Epoch {epoch}: handoffs between the PI, researcher, validators and committee"
            await self._create(key, epoch_channel_name(epoch, conv.get("created_at")), "epoch", topic,
                               " ".join((conv.get("topic") or "").split()))
        return key

    def route(self, conv: dict[str, Any] | None) -> str | None:
        if conv is None:
            return None
        return f"room:{conv['id']}" if conv["kind"] == "room" else f"epoch:{conv.get('epoch_id') or 'none'}"

    async def handle(self, ev: Event) -> None:
        body = ev.body
        if ev.kind == "conversation":
            previous = self.state.conversation(body["id"])
            self.state.remember(body)
            if body["kind"] == "room":
                key = await self.ensure_room(body)
                if body.get("status") == "closed" and (previous or {}).get("status") != "closed":
                    await self.post(key, f"*Room closed*: {escape(body.get('stop_reason') or 'closed')}. "
                                         "The channel is archived once no more messages arrive.")
                    self.state.request_close(key)
            else:
                await self.ensure_epoch(body)
            return
        conv = self.state.conversation(ev.conversation_id or "")
        key = self.route(conv)
        if key is not None and self.state.channel(key) is None:
            key = await (self.ensure_room(conv) if conv["kind"] == "room" else self.ensure_epoch(conv))
        prefix = ""
        if ev.kind == "message_conflict":
            prefix = (f":warning: *Rewrite attempt*: message `{escape(body['id'])}` was submitted again with different "
                      f"content (log #{ev.seq}). The original stays in the log; the new version follows.\n")
            await self.post(INDEX_KEY, prefix + f"Conversation `{escape(ev.conversation_id or '')}`.")
        if key is None:
            await self.post(INDEX_KEY, f"(message for unknown conversation `{escape(ev.conversation_id or '')}`)")
            key = INDEX_KEY
        sender = body.get("sender", "unknown")
        for i, chunk in enumerate(format_message(body, ev)):
            text = (prefix + chunk) if i == 0 else chunk
            try:
                await self.post(key, text, username=display(sender), icon=ROLE_ICONS.get(sender, ":robot_face:"))
            except SlackError as exc:
                if exc.error not in GONE or key == INDEX_KEY:
                    raise
                row = self.state.channel(key)
                await self.post(INDEX_KEY, f"(late message for archived <#{row['channel_id']}>)\n{text}",
                                username=display(sender), icon=ROLE_ICONS.get(sender, ":robot_face:"))

    async def archive_due(self) -> None:
        for row in self.state.due_for_archive(self.clock()):
            try:
                await self.slack.call("conversations.archive", channel=row["channel_id"])
            except SlackError as exc:
                if exc.error not in ("already_archived", *GONE):
                    log.warning("archive %s failed: %s", row["name"], exc.error)
                    continue
            self.state.mark_archived(row["key"])
            await self.post(INDEX_KEY, f"Archived <#{row['channel_id']}> (kept, never deleted).")

    def write_status(self, **extra: Any) -> None:
        head, _ = self.log.head()
        cursor = self.state.cursor
        fail = self.state.open_failure()
        status = {"cursor": cursor, "head": head, "lag": head - cursor, "updated_at": utcnow(),
                  "configured": self.slack.configured, "socket_mode": self.socket_state,
                  "failing_seq": fail["seq"] if fail else None, "attempts": fail["attempts"] if fail else 0,
                  "last_error": fail["last_error"] if fail else None, **extra}
        tmp = self.state_dir / "mirror-status.json.tmp"
        tmp.write_text(json.dumps(status))
        tmp.replace(self.state_dir / "mirror-status.json")

    async def step(self) -> float:
        """Deliver what is pending. Returns how long to sleep before the next step."""
        for ev in list(self.log.events(after=self.state.cursor, limit=200)):
            try:
                await self.handle(ev)
            except SlackError as exc:
                attempts = self.state.fail(ev.seq, exc.error)
                if exc.error in TRANSIENT or attempts < MAX_PERMANENT_ATTEMPTS:
                    self.write_status()
                    return exc.retry_after or min(300.0, 2.0 ** min(attempts, 8))
                log.error("event #%s could not be mirrored (%s); noted in the index channel", ev.seq, exc.error)
                with contextlib.suppress(SlackError):
                    await self.post(INDEX_KEY, f":warning: Log event #{ev.seq} could not be mirrored "
                                               f"({escape(exc.error)}). It is intact in the audit log.")
                self.state.resolve(ev.seq, f"skipped: {exc.error}")
            else:
                self.state.resolve(ev.seq, "delivered")
            self.state.advance(ev.seq)
        with contextlib.suppress(SlackError):
            await self.archive_due()
        self.write_status()
        return self.poll_s

    async def run(self) -> None:
        while True:
            try:
                delay = await self.step()
            except Exception:  # noqa: BLE001 - a bug in one step must not stop the mirror
                log.exception("mirror step failed")
                delay = 30.0
            await asyncio.sleep(delay)

    async def alert_loop(self, verify: Callable[[], Any], interval_s: float = 3600) -> None:
        """Hourly fresh verification; posts to the index channel when the result changes."""
        while True:
            try:
                report = await asyncio.to_thread(verify)
                if report.ok != self.last_alert_ok and (self.last_alert_ok is not None or not report.ok):
                    icon = ":white_check_mark:" if report.ok else ":rotating_light:"
                    await self.post(INDEX_KEY, f"{icon} {escape(report.summary())}")
                self.last_alert_ok = report.ok
            except Exception:  # noqa: BLE001 - retried next interval
                log.warning("verification alert failed", exc_info=True)
            await asyncio.sleep(interval_s)

    async def socket_mode(self, answer: Callable[[], str]) -> None:
        """Answer ``/audit`` over Socket Mode. Every envelope is acknowledged; nothing else is handled."""
        backoff = 5.0
        while self.slack.socket_mode:
            try:
                url = (await self.slack.call("apps.connections.open"))["url"]
                async with websockets.connect(url, max_size=2**22) as ws:
                    self.socket_state, backoff = "connected", 5.0
                    async for raw in ws:
                        envelope = json.loads(raw)
                        if envelope.get("type") == "disconnect":
                            break
                        if "envelope_id" not in envelope:
                            continue
                        ack: dict[str, Any] = {"envelope_id": envelope["envelope_id"]}
                        if envelope.get("type") == "slash_commands":
                            ack["payload"] = {"response_type": "ephemeral", "text": await asyncio.to_thread(answer)}
                        await ws.send(json.dumps(ack))
            except Exception as exc:  # noqa: BLE001 - reconnect with backoff
                log.warning("socket mode disconnected: %s", exc)
            self.socket_state = "reconnecting"
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 300.0)
