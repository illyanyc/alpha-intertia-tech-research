"""Spend reservation against epoch, day, and month caps.

Before every provider call, under one lock: reserve ``input_tokens x input price + max_tokens x
output price``. If epoch, day, or month totals (settled + still reserved) would pass a cap, the
call is refused. When the call returns, the reservation is settled to the actual cost. Parallel
calls therefore cannot all pass a check and then overshoot together.

State lives in SQLite so the day and month caps survive restarts.
"""

from __future__ import annotations

import asyncio
import math
import tomllib
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import aiosqlite
from pydantic import BaseModel, Field

from research.models import Budget

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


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

    def cost(self, model: str, input_tokens: int, output_tokens: int, day: date | None = None) -> float:
        try:
            price = self.models[model]
        except KeyError as exc:
            raise SpendError(f"no price for model {model!r}; add it to config/prices.toml") from exc
        inp, out = price.at(day or datetime.now(UTC).date())
        return (input_tokens * inp + output_tokens * out) / 1_000_000


class Caps(BaseModel):
    confirmed: bool = False
    epoch_usd: float
    day_usd: float
    month_usd: float
    epochs_per_day: int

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
    usd: float


_SCHEMA = """
CREATE TABLE IF NOT EXISTS ledger (
    id TEXT PRIMARY KEY, epoch_id TEXT NOT NULL, model TEXT NOT NULL,
    day TEXT NOT NULL, month TEXT NOT NULL, usd REAL NOT NULL, state TEXT NOT NULL,
    input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS epochs (epoch_id TEXT PRIMARY KEY, day TEXT NOT NULL, started_at TEXT NOT NULL);
"""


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
        await self._db.commit()
        return self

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
            if value > ceiling:
                raise SpendError(f"{name} cannot be raised above {ceiling} (edit config/caps.toml)")
            update[name] = value
        self.caps = self.caps.model_copy(update=update)
        return self.caps

    @staticmethod
    def _today() -> date:
        return datetime.now(UTC).date()

    async def _sum(self, where: str, arg: str) -> float:
        cur = await self.db.execute(f"SELECT COALESCE(SUM(usd), 0) FROM ledger WHERE {where} = ?", (arg,))  # noqa: S608
        (total,) = await cur.fetchone()
        return float(total)

    async def epochs_today(self) -> int:
        cur = await self.db.execute("SELECT COUNT(*) FROM epochs WHERE day = ?", (self._today().isoformat(),))
        (count,) = await cur.fetchone()
        return int(count)

    async def start_epoch(self, epoch_id: str) -> None:
        self.check_confirmed()
        async with self._lock:
            if await self.epochs_today() >= self.caps.epochs_per_day:
                raise EpochCapReached(f"{self.caps.epochs_per_day} epochs already started today")
            if await self._sum("day", self._today().isoformat()) >= self.caps.day_usd:
                raise BudgetExceeded("today's cap is spent")
            await self.db.execute(
                "INSERT INTO epochs VALUES (?, ?, ?)",
                (epoch_id, self._today().isoformat(), datetime.now(UTC).isoformat()),
            )
            await self.db.commit()

    async def reserve(self, epoch_id: str, model: str, input_tokens: int, max_tokens: int) -> Reservation:
        self.check_confirmed()
        today = self._today()
        usd = self.prices.cost(model, input_tokens, max_tokens, today)
        async with self._lock:
            checks = (
                ("epoch", await self._sum("epoch_id", epoch_id), self.caps.epoch_usd),
                ("day", await self._sum("day", today.isoformat()), self.caps.day_usd),
                ("month", await self._sum("month", today.strftime("%Y-%m")), self.caps.month_usd),
            )
            for name, used, cap in checks:
                if used + usd > cap + 1e-12:
                    raise BudgetExceeded(f"{name} cap ${cap:.2f}: used ${used:.4f}, call needs ${usd:.4f}")
            res = Reservation(id=uuid.uuid4().hex, epoch_id=epoch_id, model=model, usd=usd)
            await self.db.execute(
                "INSERT INTO ledger (id, epoch_id, model, day, month, usd, state, input_tokens, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 'reserved', ?, ?)",
                (res.id, epoch_id, model, today.isoformat(), today.strftime("%Y-%m"), usd, input_tokens,
                 datetime.now(UTC).isoformat()),
            )
            await self.db.commit()
            return res

    async def settle(self, res: Reservation, input_tokens: int, output_tokens: int) -> float:
        usd = self.prices.cost(res.model, input_tokens, output_tokens)
        async with self._lock:
            await self.db.execute(
                "UPDATE ledger SET usd = ?, state = 'settled', input_tokens = ?, output_tokens = ? WHERE id = ?",
                (usd, input_tokens, output_tokens, res.id),
            )
            await self.db.commit()
        return usd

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

    async def totals(self) -> dict[str, float]:
        today = self._today()
        return {
            "day_usd": await self._sum("day", today.isoformat()),
            "month_usd": await self._sum("month", today.strftime("%Y-%m")),
        }
