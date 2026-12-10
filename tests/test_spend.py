import asyncio
from datetime import UTC, date, datetime

import pytest

from agentfakes import caps, prices
from research.spend import (
    BudgetExceeded,
    Caps,
    EpochCapReached,
    ModelPrice,
    NotConfirmed,
    PricePoint,
    PriceTable,
    SpendError,
    SpendLedger,
)


async def open_ledger(tmp_path, price_table=None, **kw) -> SpendLedger:
    return await SpendLedger(price_table or prices(), caps(**kw), tmp_path / "s.sqlite").open()


async def test_two_parallel_calls_cannot_both_reserve_the_last_dollar(tmp_path):
    # fake-model: $1/M input, $2/M output. 500k output tokens reserve $1.00. Epoch cap $1.50.
    ledger = await open_ledger(tmp_path, epoch_usd=1.5)
    results = await asyncio.gather(
        ledger.reserve("e1", "fake-model", 0, 500_000),
        ledger.reserve("e1", "fake-model", 0, 500_000),
        return_exceptions=True,
    )
    assert sum(1 for r in results if isinstance(r, BudgetExceeded)) == 1
    assert sum(1 for r in results if not isinstance(r, Exception)) == 1


async def test_settle_replaces_reservation_with_actual_cost(tmp_path):
    ledger = await open_ledger(tmp_path, epoch_usd=1.5)
    res = await ledger.reserve("e1", "fake-model", 0, 500_000)
    assert (await ledger.budget("e1")).epoch_usd_reserved == pytest.approx(1.0)
    cost = await ledger.settle(res, 1000, 1000)
    assert cost == pytest.approx(0.003)
    b = await ledger.budget("e1")
    assert b.epoch_usd_reserved == 0 and b.epoch_usd_spent == pytest.approx(0.003)
    await ledger.reserve("e1", "fake-model", 0, 500_000)  # room again after settling


async def test_day_cap_spans_epochs(tmp_path):
    ledger = await open_ledger(tmp_path, epoch_usd=5, day_usd=1.5)
    await ledger.reserve("e1", "fake-model", 0, 500_000)
    with pytest.raises(BudgetExceeded, match="day"):
        await ledger.reserve("e2", "fake-model", 0, 500_000)


async def test_epochs_per_day(tmp_path):
    ledger = await open_ledger(tmp_path, epochs_per_day=2)
    await ledger.start_epoch("a")
    await ledger.start_epoch("b")
    with pytest.raises(EpochCapReached):
        await ledger.start_epoch("c")


async def test_unconfirmed_config_blocks_epochs(tmp_path):
    ledger = await SpendLedger(prices(confirmed=False), caps(), tmp_path / "s.sqlite").open()
    with pytest.raises(NotConfirmed):
        await ledger.start_epoch("a")
    ledger2 = await SpendLedger(prices(), Caps(**{**caps().model_dump(), "confirmed": False}),
                                tmp_path / "t.sqlite").open()
    with pytest.raises(NotConfirmed):
        await ledger2.reserve("a", "fake-model", 1, 1)


async def test_caps_can_be_lowered_not_raised(tmp_path):
    ledger = await open_ledger(tmp_path, epoch_usd=5)
    assert ledger.lower_caps(epoch_usd=1).epoch_usd == 1
    with pytest.raises(SpendError):
        ledger.lower_caps(epoch_usd=6)


def test_price_schedule_switches_on_date():
    table = PriceTable(confirmed=True, models={"flash": ModelPrice(
        provider="anthropic", input=0.75, output=3.75,
        schedule=[PricePoint(effective_from=date(2027, 1, 1), input=1.5, output=7.5)])})
    assert table.cost("flash", 1_000_000, 0, date(2026, 12, 31)) == pytest.approx(0.75)
    assert table.cost("flash", 1_000_000, 0, date(2027, 1, 1)) == pytest.approx(1.5)
    with pytest.raises(SpendError):
        table.cost("unknown", 1, 1)


def test_shipped_configs_are_confirmed_and_conservative():
    table = PriceTable.load()
    c = Caps.load()
    assert table.confirmed and c.confirmed
    assert 0 < c.epoch_usd <= c.day_usd <= c.month_usd
    assert c.epochs_per_day is None  # no count limit: the dollar caps and the pace are the brakes
    assert {m.provider for m in table.models.values()} == {"anthropic", "modal"}


async def test_epoch_days_are_new_york_days_and_old_utc_rows_are_redated(tmp_path):
    """A 7 PM ET epoch (00:00 UTC next day) counted toward the next day's epochs_per_day."""
    import aiosqlite  # noqa: PLC0415 - only this test writes a pre-migration ledger

    from research.spend import Caps, PriceTable, SpendLedger, ledger_day  # noqa: PLC0415

    seven_pm_et = datetime(2026, 12, 10, 0, 0, 26, tzinfo=UTC)
    assert ledger_day(seven_pm_et).isoformat() == "2026-12-09"
    db_path = tmp_path / "spend.sqlite"
    async with aiosqlite.connect(db_path) as db:  # the shape before the migration: UTC days
        await db.executescript(
            "CREATE TABLE ledger (id TEXT PRIMARY KEY, epoch_id TEXT NOT NULL, model TEXT NOT NULL, day TEXT NOT NULL,"
            " month TEXT NOT NULL, usd REAL NOT NULL, state TEXT NOT NULL, input_tokens INTEGER DEFAULT 0,"
            " output_tokens INTEGER DEFAULT 0, created_at TEXT NOT NULL);"
            "CREATE TABLE epochs (epoch_id TEXT PRIMARY KEY, day TEXT NOT NULL, started_at TEXT NOT NULL);")
        await db.execute("INSERT INTO epochs VALUES ('e7pm', '2026-12-10', ?)", (seven_pm_et.isoformat(),))
        await db.execute("INSERT INTO ledger (id, epoch_id, model, day, month, usd, state, created_at) VALUES "
                         "('r1', 'e7pm', 'm', '2026-12-10', '2026-12', 0.7, 'settled', ?)", (seven_pm_et.isoformat(),))
        await db.commit()
    caps = Caps(confirmed=True, epoch_usd=9.5, day_usd=28.5, month_usd=150, epochs_per_day=5)
    ledger = await SpendLedger(PriceTable(confirmed=True, models={}), caps, db_path).open()
    try:
        cur = await ledger.db.execute("SELECT day FROM epochs WHERE epoch_id = 'e7pm'")
        assert (await cur.fetchone())[0] == "2026-12-09"
        cur = await ledger.db.execute("SELECT day, month FROM ledger WHERE id = 'r1'")
        assert await cur.fetchone() == ("2026-12-09", "2026-12")
    finally:
        await ledger.close()
    reopened = await SpendLedger(PriceTable(confirmed=True, models={}), caps, db_path).open()  # idempotent
    await reopened.close()
