"""Hash chain and signed checkpoints.

Every event's ``hash`` is SHA-256 over the canonical JSON of all its other fields, ``prev_hash``
included, so changing, removing or reordering any event breaks every hash after it. A checkpoint is
an Ed25519 signature over (seq, head hash, time, previous checkpoint's signature); it pins the head so
truncating the tail, or rebuilding the whole chain, shows up against the pinned public key.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

GENESIS = "0" * 64


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def digest(body: Any) -> str:
    return hashlib.sha256(canonical(body)).hexdigest()


@dataclass(frozen=True)
class Event:
    seq: int
    ts: str
    kind: str
    key: str
    conversation_id: str | None
    digest: str
    body: dict[str, Any]
    peer_uid: int | None
    prev_hash: str
    hash: str

    def unhashed(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("hash")
        return d

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Event:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def event_hash(unhashed: dict[str, Any]) -> str:
    return hashlib.sha256(canonical(unhashed)).hexdigest()


@dataclass(frozen=True)
class Checkpoint:
    id: int
    seq: int
    head_hash: str
    ts: str
    prev_signature: str
    public_key: str
    signature: str

    def payload(self) -> bytes:
        return canonical({"id": self.id, "seq": self.seq, "head_hash": self.head_hash, "ts": self.ts,
                          "prev_signature": self.prev_signature, "public_key": self.public_key})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Checkpoint:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


class Signer:
    """Ed25519 key kept in a mode-600 file owned by the audit user."""

    def __init__(self, key: Ed25519PrivateKey) -> None:
        self._key = key
        self.public_key = _b64(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))

    @classmethod
    def load_or_create(cls, path: Path) -> Signer:
        if path.exists():
            return cls(Ed25519PrivateKey.from_private_bytes(base64.b64decode(path.read_text().strip())))
        key = Ed25519PrivateKey.generate()
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(_b64(raw) + "\n")
        path.with_suffix(".pub").write_text(cls(key).public_key + "\n")
        return cls(key)

    def sign(self, cp: Checkpoint) -> str:
        return _b64(self._key.sign(cp.payload()))


def fingerprint(public_key: str) -> str:
    return "SHA256:" + hashlib.sha256(base64.b64decode(public_key)).hexdigest()[:32]


def signature_ok(cp: Checkpoint) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(base64.b64decode(cp.public_key)).verify(
            base64.b64decode(cp.signature), cp.payload())
    except (InvalidSignature, ValueError):
        return False
    return True


@dataclass
class Problem:
    kind: str
    detail: str
    seq: int | None = None


@dataclass
class Report:
    ok: bool = True
    events: int = 0
    head_seq: int = 0
    head_hash: str = GENESIS
    checkpoints: int = 0
    last_checkpoint_seq: int = 0
    unsigned_tail: int = 0
    conflicts: int = 0
    public_key: str | None = None
    problems: list[Problem] = field(default_factory=list)
    checked_at: str = field(default_factory=utcnow)

    def add(self, kind: str, detail: str, seq: int | None = None) -> None:
        self.ok = False
        if len(self.problems) < 200:
            self.problems.append(Problem(kind, detail, seq))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        state = "verified" if self.ok else f"FAILED ({len(self.problems)} problems)"
        text = (f"Audit chain {state}: {self.events} events, head #{self.head_seq} {self.head_hash[:12]}, "
                f"{self.checkpoints} signed checkpoints (last at #{self.last_checkpoint_seq}, "
                f"{self.unsigned_tail} events after it), {self.conflicts} rewrite attempts recorded.")
        for p in self.problems[:5]:
            text += f"\n- {p.kind}" + (f" at #{p.seq}" if p.seq is not None else "") + f": {p.detail}"
        return text


def verify(events: Iterable[Event], checkpoints: Iterable[Checkpoint], *, pinned_key: str | None = None,
           start_seq: int = 1, start_prev: str = GENESIS, mirror_hashes: list[str] | None = None) -> Report:
    """Recompute the chain from ``start_seq``. ``mirror_hashes`` are the hashes in the append-only
    JSONL copy, in order from seq 1; a mismatch or a longer mirror means the database was rewritten."""
    report = Report(public_key=pinned_key)
    cps = sorted(checkpoints, key=lambda c: c.id)
    wanted = {c.seq for c in cps}
    seen: dict[int, str] = {}
    expected, prev = start_seq, start_prev
    for ev in events:
        report.events += 1
        if ev.seq != expected:
            report.add("gap", f"expected #{expected}, found #{ev.seq}", ev.seq)
        if ev.prev_hash != prev:
            report.add("prev_hash", "does not match the previous event's hash", ev.seq)
        if digest(ev.body) != ev.digest:
            report.add("digest", "body does not match its digest", ev.seq)
        if event_hash(ev.unhashed()) != ev.hash:
            report.add("hash", "event hash does not recompute", ev.seq)
        if mirror_hashes is not None:
            i = ev.seq - 1
            if i >= len(mirror_hashes):
                report.add("mirror", "event missing from the append-only JSONL copy", ev.seq)
            elif mirror_hashes[i] != ev.hash:
                report.add("mirror", "differs from the append-only JSONL copy", ev.seq)
        if ev.kind == "message_conflict":
            report.conflicts += 1
        if ev.seq in wanted:
            seen[ev.seq] = ev.hash
        expected, prev = ev.seq + 1, ev.hash
        report.head_seq, report.head_hash = ev.seq, ev.hash
    if mirror_hashes is not None and len(mirror_hashes) > report.head_seq:
        report.add("truncated", f"the JSONL copy has {len(mirror_hashes)} events, the database {report.head_seq}")

    prev_sig, last_seq = "", 0
    for cp in cps:
        report.checkpoints += 1
        key = report.public_key or cp.public_key
        report.public_key = key
        if cp.public_key != key:
            report.add("checkpoint_key", f"checkpoint {cp.id} is signed by another key", cp.seq)
        if not signature_ok(cp):
            report.add("checkpoint_signature", f"checkpoint {cp.id} signature is invalid", cp.seq)
        if cp.prev_signature != prev_sig:
            report.add("checkpoint_chain", f"checkpoint {cp.id} does not follow the previous one", cp.seq)
        if cp.seq < last_seq:
            report.add("checkpoint_order", f"checkpoint {cp.id} goes backwards", cp.seq)
        if cp.seq > report.head_seq:
            report.add("truncated", f"checkpoint {cp.id} signs #{cp.seq} but the log ends at #{report.head_seq}",
                       cp.seq)
        elif cp.seq >= start_seq and seen.get(cp.seq) != cp.head_hash:
            report.add("checkpoint_head", f"checkpoint {cp.id} signed a different hash at #{cp.seq}", cp.seq)
        prev_sig, last_seq = cp.signature, max(last_seq, cp.seq)
    report.last_checkpoint_seq = last_seq
    report.unsigned_tail = max(0, report.head_seq - last_seq)
    return report
