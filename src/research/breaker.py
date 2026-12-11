"""Per-topic circuit breaker: three epochs of a topic in a row that end blocked or errored on the same check
or stage pause that topic, so one systematic fault cannot spend the day's budget (10-11 Dec 2026: $88 overnight,
every grid epoch blocked). The topic runs again after a deploy (the API's git revision differs from the
failing epochs') or after the cooldown, whichever comes first; other topics keep their slots.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from pydantic import BaseModel

from research.epoch import EpochRecord

TRIP_AFTER = 3
COOLDOWN = timedelta(hours=2)
FAILED = ("blocked", "error")


class TopicPause(BaseModel):
    config_name: str
    corpus: str
    failing: str  # the failed check's name, or "error: <stage>"
    epochs: list[str]
    since: datetime  # when the last of the failing epochs finished
    until: datetime  # since + COOLDOWN; a deploy ends the pause earlier


def failure_keys(record: EpochRecord) -> list[str]:
    """What a failed epoch failed on, in check order: its failed checks if it was blocked, its stage if it errored."""
    if record.outcome == "error":
        stage = ": ".join((record.error or "unknown").split(": ")[:2])[:80]
        return [f"error: {stage}"]
    if record.outcome == "blocked":
        return [c.name for c in record.checks if not c.passed] or ["blocked"]
    return []


def topic_pauses(records: list[EpochRecord], *, git_rev: str, now: datetime) -> list[TopicPause]:
    by_topic: dict[str, list[EpochRecord]] = {}
    for r in records:
        if r.finished_at is None or not r.spec.config_name or r.spec.seed_epoch:
            continue
        by_topic.setdefault(r.spec.config_name, []).append(r)
    out = []
    for name, rows in by_topic.items():
        last = sorted(rows, key=lambda r: r.finished_at or now, reverse=True)[:TRIP_AFTER]
        if len(last) < TRIP_AFTER or any(r.outcome not in FAILED for r in last):
            continue
        shared = [k for k in failure_keys(last[0]) if all(k in failure_keys(r) for r in last[1:])]
        if not shared:
            continue
        latest = last[0]
        since = latest.finished_at or now
        if now >= since + COOLDOWN or (git_rev != "unknown" and latest.git_rev != git_rev):
            continue
        out.append(TopicPause(config_name=name, corpus=latest.spec.corpus, failing=shared[0],
                              epochs=[r.epoch_id for r in last], since=since, until=since + COOLDOWN))
    return out
