"""Continuous research: the spend pace and the dollar caps are the only brakes."""

from datetime import UTC, datetime, timedelta

from research.pace import compute_pace, next_day_start, typical_epoch_usd
from research.spend import LEDGER_TZ

NOON_ET_DEC10 = datetime(2026, 12, 10, 17, 0, tzinfo=UTC)  # 12:00 EST, day 10 of 31


def test_allowance_is_the_rest_of_the_month_over_the_days_left():
    p = compute_pace(NOON_ET_DEC10, month_cap=150, day_cap=28.5, month_spent=5.6, today_spent=1.0, typical=0.9)
    assert p.days_left == 22
    assert abs(p.allowance_today_usd - (150 - 4.6) / 22) < 1e-3  # spend before today is out of the month
    assert p.can_start and p.next_start is None
    assert abs(p.epochs_per_day - p.allowance_today_usd / 0.9) < 0.01


def test_underspend_carries_forward_and_the_day_cap_still_binds():
    idle = compute_pace(NOON_ET_DEC10, month_cap=150, day_cap=28.5, month_spent=0, today_spent=0, typical=1)
    busy = compute_pace(NOON_ET_DEC10, month_cap=150, day_cap=28.5, month_spent=60, today_spent=0, typical=1)
    assert idle.allowance_today_usd > busy.allowance_today_usd  # less spent so far, more per remaining day
    late = compute_pace(datetime(2026, 12, 31, 17, tzinfo=UTC), month_cap=150, day_cap=28.5, month_spent=0,
                        today_spent=0, typical=1)
    assert late.days_left == 1 and late.allowance_today_usd == 28.5  # 150 left, but the day cap holds


def test_a_used_day_pauses_until_the_next_new_york_day():
    p = compute_pace(NOON_ET_DEC10, month_cap=150, day_cap=28.5, month_spent=12, today_spent=6.5, typical=0.9)
    assert not p.can_start and "today's pace is used" in p.reason
    assert p.next_start == datetime(2026, 12, 11, tzinfo=LEDGER_TZ)
    spent = compute_pace(NOON_ET_DEC10, month_cap=150, day_cap=28.5, month_spent=149.9, today_spent=0, typical=0.9)
    assert not spent.can_start and "month cap" in spent.reason


def test_raising_the_month_cap_in_config_raises_the_pace():
    base = compute_pace(NOON_ET_DEC10, month_cap=150, day_cap=100, month_spent=5, today_spent=0, typical=1)
    more = compute_pace(NOON_ET_DEC10, month_cap=600, day_cap=100, month_spent=5, today_spent=0, typical=1)
    assert more.epochs_per_day > 3 * base.epochs_per_day


def test_typical_epoch_and_next_day():
    assert typical_epoch_usd([0.4, 1.2, 0.7], 9.5) == 0.7 and typical_epoch_usd([], 9.5) is None
    assert next_day_start(datetime(2026, 12, 11, 4, 59, tzinfo=UTC)) - timedelta(days=1) == datetime(
        2026, 12, 10, tzinfo=LEDGER_TZ)  # 11:59 PM EST is still Dec 10


async def test_no_epoch_count_limit_by_default(tmp_path):
    from research.spend import Caps, PriceTable, SpendLedger  # noqa: PLC0415

    caps = Caps(confirmed=True, epoch_usd=9.5, day_usd=28.5, month_usd=150)
    ledger = await SpendLedger(PriceTable(confirmed=True, models={}), caps, tmp_path / "s.sqlite").open()
    try:
        for i in range(12):
            await ledger.start_epoch(f"e{i}")
        assert await ledger.epochs_today() == 12
    finally:
        await ledger.close()


def test_with_no_history_an_epoch_may_start_until_the_day_is_used():
    fresh = compute_pace(NOON_ET_DEC10, month_cap=100, day_cap=20, month_spent=0, today_spent=0, typical=None,
                         epoch_cap=5)
    assert fresh.can_start and fresh.typical_epoch_usd == 5 and fresh.epochs_per_day > 0
    used = compute_pace(NOON_ET_DEC10, month_cap=100, day_cap=20, month_spent=4.6, today_spent=4.6, typical=None,
                        epoch_cap=5)
    assert not used.can_start
