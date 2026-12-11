"""Spend reservation against epoch, day, and month caps.

Before every provider call, under one lock:

* reserve ``input_tokens x input price + expected_output_tokens x output price``;
* clamp ``max_tokens`` so the call's worst case, ``input_tokens x input price + max_tokens x
  output price``, fits under every cap after settled spend and the worst case of every other call
  still in flight. A call whose clamped ``max_tokens`` is below its expected output is refused.

When the call returns, the reservation is settled to the actual cost. Because the provider never
returns more than the clamped ``max_tokens``, a settled call never lands above a cap, and parallel
calls cannot all pass a check and then overshoot together.

Holds are fixed-dollar reservations with no model call behind them (the epoch's pre-reserved
audit, a GPU batch). They count at full value as both expected and worst case until released or
settled.

State lives in SQLite so the day and month caps survive restarts.
"""

from __future__ import annotations

import asyncio
import math
import statistics
import tomllib
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import aiosqlite
from pydantic import BaseModel, Field

from research.models import Budget

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
# The epoch day (epochs_per_day, day_usd) and month are Illya's calendar days, not UTC: a 7 PM ET epoch
# belongs to that day, not to the next UTC day.
LEDGER_TZ = ZoneInfo("America/New_York")
LEDGER_SCHEMA_VERSION = 1  # 1: day and month columns are LEDGER_TZ dates (rows before it were UTC)


def ledger_day(at: datetime | None = None) -> date:
    return (at or datetime.now(UTC)).astimezone(LEDGER_TZ).date()
HOLD_PREFIX = "hold:"


class SpendError(RuntimeError):
    pass


class BudgetExceeded(SpendError):
    pass


class EpochCapReached(SpendError):
    pass


class NotConfirmed(SpendError):
    """Prices or caps have not been confirmed by Illya."""


class PricePoint(BaseModel):
    effective_from: date
    input: float
    output: float


class ModelPrice(BaseModel):
    provider: str
    input: float
    output: float
    schedule: list[PricePoint] = Field(default_factory=list)

    def at(self, day: date) -> tuple[float, float]:
        rate = (self.input, self.output)
        for point in sorted(self.schedule, key=lambda p: p.effective_from):
            if day >= point.effective_from:
                rate = (point.input, point.output)
        return rate


class PriceTable(BaseModel):
    confirmed: bool = False
    models: dict[str, ModelPrice]

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "prices.toml") -> PriceTable:
        return cls.model_validate(tomllib.loads(path.read_text()))

    def rates(self, model: str, day: date | None = None) -> tuple[float, float]:
        """USD per token (input, output)."""
        try:
            price = self.models[model]
        except KeyError as exc:
            raise SpendError(f"no price for model {model!r}; add it to config/prices.toml") from exc
        inp, out = price.at(day or datetime.now(UTC).date())
        return inp / 1_000_000, out / 1_000_000

    def cost(self, model: str, input_tokens: int, output_tokens: int, day: date | None = None) -> float:
        inp, out = self.rates(model, day)
        return input_tokens * inp + output_tokens * out


class Caps(BaseModel):
    confirmed: bool = False
    epoch_usd: float
    day_usd: float
    month_usd: float
    epochs_per_day: int | None = None  # None: no count limit; the dollar caps and the pace are the brakes
    epoch_minutes: float | None = Field(default=None, gt=0)  # wall-clock limit per epoch; None: no limit

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "caps.toml") -> Caps:
        return cls.model_validate(tomllib.loads(path.read_text()))


def estimate_tokens(text: str) -> int:
    """Conservative: about 3 bytes per token, rounded up, so reservations err high."""
    return max(1, math.ceil(len(text.encode()) / 3))


@dataclass(frozen=True, slots=True)
class Reservation:
    id: str
    epoch_id: str
    model: str
    usd: float  # expected cost, counted against the caps while in flight
    worst_usd: float = 0.0  # cost at the clamped max_tokens
    max_tokens: int = 0  # the clamped output limit the provider must be called with
    input_tokens: int = 0


class TruncationRow(BaseModel):
    """A settled call that hit its output limit (``truncated``) or a retry sent with a raised one
    (``escalated``). An escalated row with ``truncated`` empty is a recovery."""

    epoch_id: str
    role: str | None
    model: str
    at: str
    max_tokens: int
    output_tokens: int
    reasoning_tokens: int
    stop_reason: str | None
    truncated: str | None
    escalated: bool
    usd: float


_SCHEMA = """
CREATE TABLE IF NOT EXISTS ledger (
    id TEXT PRIMARY KEY, epoch_id TEXT NOT NULL, model TEXT NOT NULL,
    day TEXT NOT NULL, month TEXT NOT NULL, usd REAL NOT NULL, state TEXT NOT NULL,
    input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS epochs (epoch_id TEXT PRIMARY KEY, day TEXT NOT NULL, started_at TEXT NOT NULL);
"""
# Columns added after the first release; a ledger file from before gets them on open.
_MIGRATIONS = {
    "worst_usd": "ALTER TABLE ledger ADD COLUMN worst_usd REAL",
    "max_tokens": "ALTER TABLE ledger ADD COLUMN max_tokens INTEGER",
    "role": "ALTER TABLE ledger ADD COLUMN role TEXT",
    "stop_reason": "ALTER TABLE ledger ADD COLUMN stop_reason TEXT",
    "truncated": "ALTER TABLE ledger ADD COLUMN truncated TEXT",
    "reasoning_tokens": "ALTER TABLE ledger ADD COLUMN reasoning_tokens INTEGER",
    "escalated": "ALTER TABLE ledger ADD COLUMN escalated INTEGER",
}
# While reserved, a row counts at its worst case; rows from before the migration count at usd.
_WORST = "CASE WHEN state = 'reserved' THEN MAX(usd, COALESCE(worst_usd, usd)) ELSE usd END"


class SpendLedger:
    def __init__(self, prices: PriceTable, caps: Caps, db_path: Path, *, require_confirmed: bool = True) -> None:
        self.prices = prices
        self._file_caps = caps
        self.caps = caps.model_copy()
        self._db_path = db_path
        self._require_confirmed = require_confirmed
        self._lock = asyncio.Lock()
        self._db: aiosqlite.Connection | None = None

    async def open(self) -> SpendLedger:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self._db_path)
        await self._db.executescript(_SCHEMA)
        cur = await self._db.execute("PRAGMA table_info(ledger)")
        have = {row[1] for row in await cur.fetchall()}
        for column, ddl in _MIGRATIONS.items():
            if column not in have:
                await self._db.execute(ddl)
        cur = await self._db.execute("PRAGMA table_info(epochs)")
        if "corpus" not in {row[1] for row in await cur.fetchall()}:
            await self._db.execute("ALTER TABLE epochs ADD COLUMN corpus TEXT")  # research topic, tagged by the API
        cur = await self._db.execute("PRAGMA user_version")
        (version,) = await cur.fetchone()
        if version < LEDGER_SCHEMA_VERSION:
            await self._redate()
        await self._db.commit()
        return self

    async def _redate(self) -> None:
        """Move existing rows from UTC days to LEDGER_TZ days, from each row's own timestamp."""
        assert self._db is not None
        cur = await self._db.execute("SELECT id, created_at FROM ledger")
        for row_id, created in await cur.fetchall():
            day = ledger_day(datetime.fromisoformat(created))
            await self._db.execute("UPDATE ledger SET day = ?, month = ? WHERE id = ?",
                                   (day.isoformat(), day.strftime("%Y-%m"), row_id))
        cur = await self._db.execute("SELECT epoch_id, started_at FROM epochs")
        for epoch_id, started in await cur.fetchall():
            await self._db.execute("UPDATE epochs SET day = ? WHERE epoch_id = ?",
                                   (ledger_day(datetime.fromisoformat(started)).isoformat(), epoch_id))
        await self._db.execute(f"PRAGMA user_version = {LEDGER_SCHEMA_VERSION}")

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise SpendError("ledger is not open")
        return self._db

    def check_confirmed(self) -> None:
        if not self._require_confirmed:
            return
        missing = [n for n, ok in (("config/prices.toml", self.prices.confirmed),
                                   ("config/caps.toml", self.caps.confirmed)) if not ok]
        if missing:
            raise NotConfirmed(f"set confirmed = true in {', '.join(missing)} before running an epoch")

    def lower_caps(self, **values: float) -> Caps:
        """Lower caps for this process. Raising above the file values is refused."""
        update: dict[str, float] = {}
        for name, value in values.items():
            ceiling = getattr(self._file_caps, name)
            if ceiling is not None and value > ceiling:
                raise SpendError(f"{name} cannot be raised above {ceiling} (edit config/caps.toml)")
            update[name] = value
        self.caps = self.caps.model_copy(update=update)
        return self.caps

    @staticmethod
    def _today() -> date:
        return ledger_day()

    def today(self) -> date:
        """The ledger's current day (America/New_York)."""
        return self._today()

    async def _sum(self, where: str, arg: str, expr: str = "usd") -> float:
        cur = await self.db.execute(f"SELECT COALESCE(SUM({expr}), 0) FROM ledger WHERE {where} = ?", (arg,))  # noqa: S608
        (total,) = await cur.fetchone()
        return float(total)

    async def _scopes(self, epoch_id: str, today: date, epoch_cap: float | None) -> list[tuple[str, float, float]]:
        """(scope, settled + worst case of everything in flight, cap) for epoch, day, and month."""
        cap = self.caps.epoch_usd if epoch_cap is None else min(epoch_cap, self.caps.epoch_usd)
        return [
            ("epoch", await self._sum("epoch_id", epoch_id, _WORST), cap),
            ("day", await self._sum("day", today.isoformat(), _WORST), self.caps.day_usd),
            ("month", await self._sum("month", today.strftime("%Y-%m"), _WORST), self.caps.month_usd),
        ]

    async def epochs_today(self) -> int:
        cur = await self.db.execute("SELECT COUNT(*) FROM epochs WHERE day = ?", (self._today().isoformat(),))
        (count,) = await cur.fetchone()
        return int(count)

    async def start_epoch(self, epoch_id: str) -> None:
        """Count a new epoch against the daily caps. Starting the same id again (a worker's retry, or a
        fallback to cloud) is not a new epoch: what it already spent stays on it."""
        self.check_confirmed()
        async with self._lock:
            cur = await self.db.execute("SELECT 1 FROM epochs WHERE epoch_id = ?", (epoch_id,))
            if await cur.fetchone() is not None:
                return
            if self.caps.epochs_per_day is not None and await self.epochs_today() >= self.caps.epochs_per_day:
                raise EpochCapReached(f"{self.caps.epochs_per_day} epochs already started today")
            if await self._sum("day", self._today().isoformat()) >= self.caps.day_usd:
                raise BudgetExceeded("today's cap is spent")
            await self.db.execute(
                "INSERT INTO epochs (epoch_id, day, started_at) VALUES (?, ?, ?)",
                (epoch_id, self._today().isoformat(), datetime.now(UTC).isoformat()),
            )
            await self.db.commit()

    async def reserve(
        self,
        epoch_id: str,
        model: str,
        input_tokens: int,
        max_tokens: int,
        *,
        expected_output_tokens: int | None = None,
        role: str | None = None,
        epoch_cap: float | None = None,
    ) -> Reservation:
        """Reserve the expected cost and clamp ``max_tokens`` so the worst case fits every cap.

        ``expected_output_tokens`` defaults to ``max_tokens`` (fully conservative). ``epoch_cap``
        may only lower the epoch cap for this ledger key (a room budget, for example).
        """
        self.check_confirmed()
        if max_tokens < 1:
            raise SpendError("max_tokens must be positive")
        expected = max_tokens if expected_output_tokens is None else min(max(1, expected_output_tokens), max_tokens)
        today = self._today()
        in_rate, out_rate = self.prices.rates(model, today)
        input_usd = input_tokens * in_rate
        async with self._lock:
            limit = max_tokens
            for name, used, cap in await self._scopes(epoch_id, today, epoch_cap):
                room = cap - used - input_usd
                fits = max_tokens if out_rate <= 0 else math.floor((room + 1e-12) / out_rate)
                if room < -1e-12 or fits < expected:
                    need = input_usd + expected * out_rate
                    raise BudgetExceeded(f"{name} cap ${cap:.2f}: settled + in-flight worst case ${used:.4f}, "
                                         f"call needs ${need:.4f} at its expected output")
                limit = min(limit, fits)
            usd = input_usd + expected * out_rate
            worst = input_usd + limit * out_rate
            res = Reservation(id=uuid.uuid4().hex, epoch_id=epoch_id, model=model, usd=usd, worst_usd=worst,
                              max_tokens=limit, input_tokens=input_tokens)
            await self.db.execute(
                "INSERT INTO ledger (id, epoch_id, model, day, month, usd, state, input_tokens, created_at, "
                "worst_usd, max_tokens, role) VALUES (?, ?, ?, ?, ?, ?, 'reserved', ?, ?, ?, ?, ?)",
                (res.id, epoch_id, model, today.isoformat(), today.strftime("%Y-%m"), usd, input_tokens,
                 datetime.now(UTC).isoformat(), worst, limit, role),
            )
            await self.db.commit()
            return res

    async def settle(self, res: Reservation, input_tokens: int, output_tokens: int, *,
                     stop_reason: str | None = None, truncated: str | None = None, reasoning_tokens: int = 0,
                     escalated: bool = False) -> float:
        """Settle to the actual cost. ``truncated`` names how the reply fell short of its limit, if it did;
        ``escalated`` marks a retry sent with a raised limit after such a reply."""
        usd = self.prices.cost(res.model, input_tokens, output_tokens)
        async with self._lock:
            await self.db.execute(
                "UPDATE ledger SET usd = ?, state = 'settled', input_tokens = ?, output_tokens = ?, stop_reason = ?, "
                "truncated = ?, reasoning_tokens = ?, escalated = ? WHERE id = ?",
                (usd, input_tokens, output_tokens, stop_reason, truncated, reasoning_tokens, int(escalated), res.id),
            )
            await self.db.commit()
        return usd

    async def truncations(self, epoch_id: str | None = None, *, day: date | None = None,
                          limit: int = 200) -> list[TruncationRow]:
        """Calls that hit their output limit or were retried with a raised one, newest first."""
        day_s = day.isoformat() if day else None
        cur = await self.db.execute(
            "SELECT epoch_id, role, model, created_at, max_tokens, output_tokens, COALESCE(reasoning_tokens, 0), "
            "stop_reason, truncated, COALESCE(escalated, 0), usd FROM ledger "
            "WHERE (truncated IS NOT NULL OR escalated = 1) AND (? IS NULL OR epoch_id = ?) AND (? IS NULL OR day = ?) "
            "ORDER BY created_at DESC LIMIT ?", (epoch_id, epoch_id, day_s, day_s, limit))
        return [TruncationRow(epoch_id=r[0], role=r[1], model=r[2], at=r[3], max_tokens=r[4] or 0,
                              output_tokens=r[5] or 0, reasoning_tokens=r[6], stop_reason=r[7], truncated=r[8],
                              escalated=bool(r[9]), usd=r[10]) for r in await cur.fetchall()]

    async def hold(self, epoch_id: str, label: str, usd: float, *, epoch_cap: float | None = None) -> Reservation:
        """Reserve a fixed amount with no model call behind it. Refused if it would pass a cap."""
        self.check_confirmed()
        if usd < 0:
            raise SpendError("a hold cannot be negative")
        today = self._today()
        async with self._lock:
            for name, used, cap in await self._scopes(epoch_id, today, epoch_cap):
                if used + usd > cap + 1e-12:
                    raise BudgetExceeded(f"{name} cap ${cap:.2f}: in use ${used:.4f}, hold {label} needs ${usd:.4f}")
            res = Reservation(id=uuid.uuid4().hex, epoch_id=epoch_id, model=HOLD_PREFIX + label, usd=usd,
                              worst_usd=usd)
            await self.db.execute(
                "INSERT INTO ledger (id, epoch_id, model, day, month, usd, state, created_at, worst_usd) "
                "VALUES (?, ?, ?, ?, ?, ?, 'reserved', ?, ?)",
                (res.id, epoch_id, res.model, today.isoformat(), today.strftime("%Y-%m"), usd,
                 datetime.now(UTC).isoformat(), usd),
            )
            await self.db.commit()
            return res

    async def release(self, res: Reservation) -> None:
        """Drop a hold that is still reserved. Releasing twice, or a settled row, does nothing."""
        async with self._lock:
            await self.db.execute("DELETE FROM ledger WHERE id = ? AND state = 'reserved'", (res.id,))
            await self.db.commit()

    async def settle_hold(self, res: Reservation, usd: float) -> float:
        """Settle a hold to what was actually spent (a GPU batch billed by the second)."""
        async with self._lock:
            await self.db.execute("UPDATE ledger SET usd = ?, state = 'settled' WHERE id = ?", (usd, res.id))
            await self.db.commit()
        return usd

    async def median_output(self, role: str, model: str, *, min_epochs: int = 10) -> int | None:
        """Median settled output tokens for ``role`` on ``model``, once it ran in ``min_epochs`` epochs."""
        cur = await self.db.execute(
            "SELECT epoch_id, output_tokens FROM ledger WHERE role = ? AND model = ? AND state = 'settled' "
            "AND epoch_id IN (SELECT epoch_id FROM epochs) ORDER BY created_at DESC LIMIT 500",
            (role, model),
        )
        rows = await cur.fetchall()
        if len({epoch for epoch, _ in rows}) < min_epochs:
            return None
        return max(1, round(statistics.median(int(tokens) for _, tokens in rows)))

    async def budget(self, epoch_id: str) -> Budget:
        cur = await self.db.execute(
            "SELECT state, COALESCE(SUM(usd), 0) FROM ledger WHERE epoch_id = ? GROUP BY state", (epoch_id,)
        )
        totals = {state: float(v) for state, v in await cur.fetchall()}
        return Budget(
            epoch_usd_cap=self.caps.epoch_usd,
            day_usd_cap=self.caps.day_usd,
            month_usd_cap=self.caps.month_usd,
            epoch_usd_reserved=totals.get("reserved", 0.0),
            epoch_usd_spent=totals.get("settled", 0.0),
            epochs_today=await self.epochs_today(),
            epochs_per_day_cap=self.caps.epochs_per_day,
        )

    async def totals(self, corpus: str | None = None) -> dict[str, float]:
        """Settled plus reserved spend today and this month; with ``corpus``, only that topic's epochs."""
        today = self._today()
        if corpus is None:
            return {
                "day_usd": await self._sum("day", today.isoformat()),
                "month_usd": await self._sum("month", today.strftime("%Y-%m")),
            }
        out = {}
        for key, col, value in (("day_usd", "day", today.isoformat()), ("month_usd", "month", today.strftime("%Y-%m"))):
            cur = await self.db.execute(
                f"SELECT COALESCE(SUM(l.usd), 0) FROM ledger l JOIN epochs e ON e.epoch_id = l.epoch_id "  # noqa: S608
                f"WHERE l.{col} = ? AND e.corpus = ?", (value, corpus))
            (total,) = await cur.fetchone()
            out[key] = float(total)
        return out

    async def epochs_today_for(self, corpus: str) -> int:
        cur = await self.db.execute("SELECT COUNT(*) FROM epochs WHERE day = ? AND corpus = ?",
                                    (self._today().isoformat(), corpus))
        (count,) = await cur.fetchone()
        return int(count)

    async def untagged_epochs(self) -> list[str]:
        """This month's epochs whose research topic is not recorded yet."""
        cur = await self.db.execute("SELECT epoch_id FROM epochs WHERE corpus IS NULL AND day LIKE ?",
                                    (self._today().strftime("%Y-%m") + "%",))
        return [r[0] for r in await cur.fetchall()]

    async def tag_epoch(self, epoch_id: str, corpus: str) -> None:
        async with self._lock:
            await self.db.execute("UPDATE epochs SET corpus = ? WHERE epoch_id = ?", (corpus, epoch_id))
            await self.db.commit()

    async def epoch_corpora(self) -> dict[str, str]:
        cur = await self.db.execute("SELECT epoch_id, corpus FROM epochs WHERE corpus IS NOT NULL")
        return {r[0]: r[1] for r in await cur.fetchall()}
