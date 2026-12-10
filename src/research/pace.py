"""Spend pacing: the only brake on continuous research besides the dollar caps.

Today's allowance is what is left of the month (before today) divided by the days left, today included, capped
by the day cap. Underspend carries forward on its own: an idle day leaves more month for fewer days. When
today's spend plus a typical epoch would pass the allowance, new epochs wait for the next America/New_York day.
"""

from __future__ import annotations

import calendar
from datetime import datetime, timedelta

from pydantic import BaseModel

from research.spend import LEDGER_TZ


class Pace(BaseModel):
    month_cap_usd: float
    day_cap_usd: float
    month_spent_usd: float
    today_spent_usd: float
    days_left: int  # in the month, today included
    allowance_today_usd: float
    typical_epoch_usd: float
    epochs_per_day: float  # at today's allowance and the typical epoch cost
    can_start: bool
    reason: str = ""
    next_start: datetime | None  # None: as soon as the queue is free


def typical_epoch_usd(costs: list[float], epoch_cap: float) -> float | None:
    """Median of recent finished epochs' costs; None until there are any (``epoch_cap`` is kept for callers)."""
    costs = sorted(c for c in costs if c > 0)
    return costs[len(costs) // 2] if costs else None


def next_day_start(now: datetime) -> datetime:
    local = now.astimezone(LEDGER_TZ)
    return datetime(local.year, local.month, local.day, tzinfo=LEDGER_TZ) + timedelta(days=1)


def compute_pace(now: datetime, *, month_cap: float, day_cap: float, month_spent: float, today_spent: float,
                 typical: float | None, epoch_cap: float | None = None) -> Pace:
    """``typical`` None (no epoch history yet): an epoch may start while today's allowance is not used, and the
    epochs-per-day estimate uses ``epoch_cap``."""
    estimate = typical if typical is not None else (epoch_cap or 0.0)
    need = typical or 0.0
    local = now.astimezone(LEDGER_TZ)
    days_left = calendar.monthrange(local.year, local.month)[1] - local.day + 1
    before_today = max(0.0, month_cap - (month_spent - today_spent))
    allowance = min(day_cap, before_today / days_left)
    epochs = allowance / estimate if estimate > 0 else 0.0
    reason = ""
    if month_spent + need >= month_cap - 1e-9 and month_spent + need > 0:
        reason = f"the month cap (${month_cap:.2f}) has no room for a typical ${need:.2f} epoch"
    elif today_spent + need >= allowance - 1e-9 and (need > 0 or today_spent >= allowance):
        reason = (f"today's pace is used: ${today_spent:.2f} of ${allowance:.2f} "
                  f"(${before_today:.2f} left in the month over {days_left} day(s))")
    can = not reason
    return Pace(month_cap_usd=month_cap, day_cap_usd=day_cap, month_spent_usd=round(month_spent, 4),
                today_spent_usd=round(today_spent, 4), days_left=days_left, allowance_today_usd=round(allowance, 4),
                typical_epoch_usd=round(estimate, 4), epochs_per_day=round(epochs, 2), can_start=can, reason=reason,
                next_start=None if can else next_day_start(now))
