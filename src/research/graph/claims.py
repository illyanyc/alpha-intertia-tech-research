"""Claims as nodes: the persistent world model across epochs.

Only the epoch runner writes here, after the record and manifest are persisted and the gates have run.
Agents read claim history (the PI before choosing an agenda) so the loop does not re-propose a dead idea.

* ``claims``: the card statement (``<epoch>:main``) and each math claim (``<epoch>:math<N>``), with status
  supported / refuted / unverified / refused derived from gate results, never from a model's opinion;
* ``claim_uses``: concepts of the current graph build named in the claim;
* ``supports``: hit ids the card cited for or against the claim, written only when the quote-match check
  ("Pack") passed, with a hash of the stored quote;
* ``derived_from``: math claims point at the card statement.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import duckdb
from pydantic import BaseModel

if TYPE_CHECKING:  # epoch imports the graph service, so the record type is only needed for checking
    from research.epoch import EpochRecord

ClaimStatus = Literal["supported", "refuted", "unverified", "refused"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS claims (
    claim_id VARCHAR PRIMARY KEY, epoch_id VARCHAR NOT NULL, corpus VARCHAR, phenomenon VARCHAR,
    text VARCHAR NOT NULL, kind VARCHAR, status VARCHAR NOT NULL, lean_status VARCHAR, notebook_hash VARCHAR,
    outcome VARCHAR, created_at VARCHAR
);
CREATE TABLE IF NOT EXISTS claim_uses (claim_id VARCHAR NOT NULL, concept_id VARCHAR NOT NULL, label VARCHAR);
CREATE TABLE IF NOT EXISTS supports (
    claim_id VARCHAR NOT NULL, hit_id VARCHAR NOT NULL, quote_hash VARCHAR, verdict VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS derived_from (claim_id VARCHAR NOT NULL, parent_id VARCHAR NOT NULL);
"""


_HISTORY_SELECT = (
    "SELECT c.claim_id, c.epoch_id, c.corpus, c.phenomenon, c.text, c.kind, c.status, c.lean_status, c.outcome, "
    "c.created_at, list(u.label) FILTER (WHERE u.label IS NOT NULL) "
    "FROM claims c LEFT JOIN claim_uses u USING (claim_id)"
)


class ClaimView(BaseModel):
    claim_id: str
    epoch_id: str
    corpus: str | None
    phenomenon: str | None
    text: str
    kind: str | None
    status: ClaimStatus
    lean_status: str | None
    outcome: str | None
    created_at: str | None
    concepts: list[str] = []

    def line(self) -> str:
        day = (self.created_at or "")[:10]
        return f"[{self.status}] {self.text[:300]} (epoch {self.epoch_id}, {day})"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def main_status(record: EpochRecord) -> ClaimStatus:
    if record.outcome == "refused" or (record.card is not None and record.card.refused):
        return "refused"
    if record.outcome == "matched":
        return "supported"
    if record.model is not None and record.model.required and not record.model.matched:
        return "refuted"
    return "unverified"


def math_status(status: str) -> ClaimStatus:
    return {"proved": "supported", "failed": "refuted"}.get(status, "unverified")  # type: ignore[return-value]


ConceptLinker = Callable[[str], list[tuple[str, str]]]


class ClaimStore:
    """Opened on first use: DuckDB allows one writing process per file, and that process is the API."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._db: duckdb.DuckDBPyConnection | None = None
        self._lock = threading.RLock()

    @property
    def _con(self) -> duckdb.DuckDBPyConnection:
        with self._lock:
            if self._db is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._db = duckdb.connect(str(self.path))
                self._db.execute(_SCHEMA)
            return self._db

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def record_epoch(self, record: EpochRecord, link: ConceptLinker | None = None) -> list[str]:
        """Write the epoch's claims. Errors and budget stops wrote no gated result, so they add nothing."""
        card = record.card
        if card is None or record.outcome in (None, "error", "budget"):
            return []
        now = datetime.now(UTC).isoformat()
        main = f"{record.epoch_id}:main"
        lean = None if record.lean is None else ("proved" if record.lean.ok else "failed")
        notebook = _sha(record.model.notebook) if record.model is not None and record.model.notebook else None
        text = card.statement or f"refused: {card.phenomenon}"
        status = main_status(record)
        rows = [(main, text, "engineering" if record.path is not None and not card.math_claims else "physics",
                 status, lean, notebook)]
        for i, mc in enumerate(card.math_claims):
            sub = "refused" if status == "refused" else math_status(mc.status)
            rows.append((f"{record.epoch_id}:math{i}", mc.english, mc.kind, sub, mc.status, None))
        quotes_ok = any(c.name == "Pack" and c.passed for c in record.checks)
        hits = {h.id: h for h in record.pack.all_hits()} if record.pack is not None else {}
        with self._lock:
            con = self._con
            con.execute("BEGIN")
            ids = [r[0] for r in rows]
            for table in ("claims", "claim_uses", "supports", "derived_from"):
                con.execute(f"DELETE FROM {table} WHERE claim_id IN (SELECT unnest(?))", [ids])  # noqa: S608
            for claim_id, ctext, kind, status, lean_status, nb in rows:
                con.execute("INSERT INTO claims VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            [claim_id, record.epoch_id, record.spec.corpus, record.spec.phenomenon, ctext, kind,
                             status, lean_status, nb, record.outcome, now])
                for cid, label in (link(f"{ctext}\n{record.spec.phenomenon}") if link else []):
                    con.execute("INSERT INTO claim_uses VALUES (?, ?, ?)", [claim_id, cid, label])
                if claim_id != main:
                    con.execute("INSERT INTO derived_from VALUES (?, ?)", [claim_id, main])
            if quotes_ok:
                for verdict, ids_ in (("supports", card.supported_by), ("refutes", card.ruled_out_by)):
                    for hit_id in ids_:
                        if hit_id in hits:
                            con.execute("INSERT INTO supports VALUES (?, ?, ?, ?)",
                                        [main, hit_id, _sha(hits[hit_id].quote), verdict])
            con.execute("COMMIT")
        return ids

    def history(self, *, concept_ids: list[str] | None = None, text: str | None = None, corpus: str | None = None,
                limit: int = 20) -> list[ClaimView]:
        where, args = [], []
        if concept_ids:
            where.append("c.claim_id IN (SELECT claim_id FROM claim_uses WHERE concept_id IN (SELECT unnest(?)))")
            args.append(concept_ids)
        if text:
            where.append("(c.text ILIKE ? OR c.phenomenon ILIKE ?)")
            args += [f"%{text}%"] * 2
        clause = " OR ".join(where) or "TRUE"
        if corpus:
            clause = f"({clause}) AND c.corpus = ?"
            args.append(corpus)
        # The clause is built from constant fragments; every value is a bound parameter.
        sql = " ".join([_HISTORY_SELECT, "WHERE", clause,
                        "GROUP BY ALL ORDER BY c.created_at DESC, c.claim_id LIMIT ?"])
        with self._lock:
            rows = self._con.execute(sql, [*args, limit]).fetchall()
        return [ClaimView(claim_id=r[0], epoch_id=r[1], corpus=r[2], phenomenon=r[3], text=r[4], kind=r[5],
                          status=r[6], lean_status=r[7], outcome=r[8], created_at=r[9], concepts=list(r[10] or []))
                for r in rows]

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._con.execute("SELECT status, COUNT(*) FROM claims GROUP BY status").fetchall()
        return {r[0]: int(r[1]) for r in rows}
