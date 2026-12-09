"""The reservation rule: input at the input rate plus expected output at the output rate, with
max_tokens clamped under the same lock so the worst case fits every cap after settled spend and the
worst case of every other call in flight."""

import asyncio
import sqlite3

import pytest

from agentfakes import caps, prices
from research.models_client import ModelClient, ProviderReply, Route, Routing
from research.spend import BudgetExceeded, ModelPrice, PriceTable, SpendLedger

# fake-model: $1/M input, $2/M output.
FABLE = PriceTable(confirmed=True, models={"claude-fable-5-2": ModelPrice(provider="anthropic", input=8, output=40)})


async def open_ledger(tmp_path, table=None, **kw) -> SpendLedger:
    return await SpendLedger(table or prices(), caps(**kw), tmp_path / "s.sqlite").open()


async def test_input_at_input_rate_and_expected_output_at_output_rate(tmp_path):
    ledger = await open_ledger(tmp_path)
    res = await ledger.reserve("e1", "fake-model", 100_000, 50_000, expected_output_tokens=10_000)
    assert res.usd == pytest.approx(0.10 + 0.02)  # 100k x $1/M + 10k x $2/M
    assert res.worst_usd == pytest.approx(0.10 + 0.10)  # at the full 50k max_tokens
    assert res.max_tokens == 50_000
    assert (await ledger.budget("e1")).epoch_usd_reserved == pytest.approx(0.12)


async def test_expected_output_defaults_to_max_tokens(tmp_path):
    ledger = await open_ledger(tmp_path)
    res = await ledger.reserve("e1", "fake-model", 0, 1000)
    assert res.usd == res.worst_usd == pytest.approx(0.002)


async def test_max_tokens_is_clamped_to_fit_the_cap(tmp_path):
    ledger = await open_ledger(tmp_path, epoch_usd=0.10)
    res = await ledger.reserve("e1", "fake-model", 20_000, 100_000, expected_output_tokens=5_000)
    # $0.02 input leaves $0.08 of output = 40k tokens, below the requested 100k.
    assert res.max_tokens == 40_000
    assert res.worst_usd == pytest.approx(0.10)


async def test_clamp_counts_the_worst_case_of_other_calls_in_flight(tmp_path):
    ledger = await open_ledger(tmp_path, epoch_usd=1.0)
    first = await ledger.reserve("e1", "fake-model", 0, 300_000, expected_output_tokens=10_000)
    assert first.usd == pytest.approx(0.02) and first.worst_usd == pytest.approx(0.60)
    second = await ledger.reserve("e1", "fake-model", 0, 300_000, expected_output_tokens=10_000)
    # $1.00 - $0.60 in-flight worst case leaves 200k output tokens, not the $0.98 the expected costs suggest.
    assert second.max_tokens == 200_000
    with pytest.raises(BudgetExceeded, match="epoch"):
        await ledger.reserve("e1", "fake-model", 0, 300_000, expected_output_tokens=10_000)
    await ledger.settle(first, 0, 1000)  # settling frees the first call's unused worst case
    third = await ledger.reserve("e1", "fake-model", 0, 300_000, expected_output_tokens=10_000)
    assert third.max_tokens == 299_000  # $1.00 - $0.002 settled - $0.40 second call in flight


async def test_refused_when_the_clamp_falls_below_expected_output(tmp_path):
    ledger = await open_ledger(tmp_path, epoch_usd=0.01)
    with pytest.raises(BudgetExceeded, match="expected output"):
        await ledger.reserve("e1", "fake-model", 0, 100_000, expected_output_tokens=10_000)


async def test_two_parallel_calls_cannot_both_reserve_the_last_dollar(tmp_path):
    ledger = await open_ledger(tmp_path, epoch_usd=1.5)
    results = await asyncio.gather(
        ledger.reserve("e1", "fake-model", 0, 500_000, expected_output_tokens=400_000),
        ledger.reserve("e1", "fake-model", 0, 500_000, expected_output_tokens=400_000),
        return_exceptions=True,
    )
    ok = [r for r in results if not isinstance(r, Exception)]
    assert len(ok) == 1 and sum(isinstance(r, BudgetExceeded) for r in results) == 1


async def test_day_and_month_caps_clamp_too(tmp_path):
    ledger = await open_ledger(tmp_path, epoch_usd=5, day_usd=0.5)
    await ledger.settle(await ledger.reserve("a", "fake-model", 0, 100_000), 0, 100_000)  # $0.20 settled today
    res = await ledger.reserve("b", "fake-model", 0, 1_000_000, expected_output_tokens=1000)
    assert res.max_tokens == 150_000  # $0.30 left in the day


class EchoMaxProvider:
    """Uses every output token it is allowed: the worst case."""

    name = "fake"

    def __init__(self) -> None:
        self.max_tokens: list[int] = []

    async def complete(self, *, model: str, system: str, user: str, max_tokens: int) -> ProviderReply:
        self.max_tokens.append(max_tokens)
        return ProviderReply(text="{}", input_tokens=len(system + user) // 3, output_tokens=max_tokens)


async def test_a_clamped_call_cannot_settle_above_its_cap(tmp_path):
    ledger = await open_ledger(tmp_path, epoch_usd=0.05)
    routing = Routing(agents={"solver": Route(model="fake-model", max_tokens=1_000_000, expected_output_tokens=2000)})
    provider = EchoMaxProvider()
    client = ModelClient(ledger, routing, {"fake": provider})
    for _ in range(3):
        try:
            await client.complete("e1", "solver", "system", "user prompt")
        except BudgetExceeded:
            break
    b = await ledger.budget("e1")
    assert provider.max_tokens[0] < 1_000_000  # the provider was called with the clamped limit
    assert b.epoch_usd_spent <= 0.05 + 1e-9 and b.epoch_usd_reserved == 0


async def test_failed_call_keeps_its_clamped_worst_case(tmp_path):
    class Boom:
        name = "fake"

        async def complete(self, **kw):
            raise RuntimeError("provider down")

    ledger = await open_ledger(tmp_path, epoch_usd=0.05)
    routing = Routing(agents={"solver": Route(model="fake-model", max_tokens=1_000_000, expected_output_tokens=2000)})
    with pytest.raises(RuntimeError):
        await ModelClient(ledger, routing, {"fake": Boom()}).complete("e1", "solver", "s", "u")
    assert (await ledger.budget("e1")).epoch_usd_spent <= 0.05 + 1e-9


async def test_fable_pi_call_fits_late_in_an_epoch():
    """The old rule (input + max_tokens at the output price) cost $1.24 per Fable call and blocked
    the PI decision after $0.76 of a $2 epoch. The new rule reserves about $0.24."""
    table = FABLE
    assert (25_000 + 6_000) * 40 / 1e6 == pytest.approx(1.24)
    assert table.cost("claude-fable-5-2", 15_000, 3_000) == pytest.approx(0.24)


async def test_fable_pi_decision_reserves_after_most_of_the_epoch_is_spent(tmp_path):
    table = FABLE
    ledger = await SpendLedger(table, caps(epoch_usd=2.0), tmp_path / "s.sqlite").open()
    spent = await ledger.hold("e1", "workers", 1.50)
    await ledger.settle_hold(spent, 1.50)
    res = await ledger.reserve("e1", "claude-fable-5-2", 15_000, 6_000, expected_output_tokens=3_000)
    assert res.usd == pytest.approx(0.24) and res.max_tokens == 6_000


async def test_holds_count_until_released_or_settled(tmp_path):
    ledger = await open_ledger(tmp_path, epoch_usd=1.0)
    hold = await ledger.hold("e1", "faculty", 0.8)
    with pytest.raises(BudgetExceeded):
        await ledger.reserve("e1", "fake-model", 0, 200_000)  # $0.40 worst case does not fit next to the hold
    with pytest.raises(BudgetExceeded):
        await ledger.hold("e1", "more", 0.3)
    await ledger.release(hold)
    await ledger.release(hold)  # idempotent
    assert (await ledger.budget("e1")).epoch_usd_reserved == 0
    gpu = await ledger.hold("batch", "leanstral", 0.83)
    assert await ledger.settle_hold(gpu, 0.20) == 0.20
    assert (await ledger.budget("batch")).epoch_usd_spent == pytest.approx(0.20)


async def test_room_cap_lowers_the_epoch_cap_for_its_key_only(tmp_path):
    ledger = await open_ledger(tmp_path, epoch_usd=5)
    res = await ledger.reserve("room-1", "fake-model", 0, 1_000_000, expected_output_tokens=1000, epoch_cap=0.1)
    assert res.max_tokens == 50_000
    res2 = await ledger.reserve("room-1", "fake-model", 0, 1_000_000, expected_output_tokens=1000, epoch_cap=99)
    assert res2.max_tokens == 1_000_000  # a cap above the file value is ignored, never raised


async def test_old_ledger_file_is_migrated(tmp_path):
    path = tmp_path / "s.sqlite"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE ledger (id TEXT PRIMARY KEY, epoch_id TEXT NOT NULL, model TEXT NOT NULL, day TEXT NOT NULL,
            month TEXT NOT NULL, usd REAL NOT NULL, state TEXT NOT NULL, input_tokens INTEGER DEFAULT 0,
            output_tokens INTEGER DEFAULT 0, created_at TEXT NOT NULL);
        CREATE TABLE epochs (epoch_id TEXT PRIMARY KEY, day TEXT NOT NULL, started_at TEXT NOT NULL);
    """)
    con.execute("INSERT INTO ledger VALUES ('x', 'e1', 'fake-model', date('now'), strftime('%Y-%m', 'now'), 0.9, "
                "'reserved', 0, 0, datetime('now'))")
    con.commit()
    con.close()
    ledger = await SpendLedger(prices(), caps(epoch_usd=1.0), path).open()
    res = await ledger.reserve("e1", "fake-model", 0, 100_000, expected_output_tokens=1000)
    assert res.max_tokens == 50_000  # the old in-flight row counts at its usd


async def test_measured_median_replaces_config_after_ten_epochs(tmp_path):
    ledger = await open_ledger(tmp_path, epochs_per_day=50)
    routing = Routing(agents={"solver": Route(model="fake-model", max_tokens=8000, expected_output_tokens=4000)})
    client = ModelClient(ledger, routing, {})
    for i in range(9):
        await ledger.start_epoch(f"e{i}")
        res = await ledger.reserve(f"e{i}", "fake-model", 10, 8000, role="solver")
        await ledger.settle(res, 10, 1000 + i)
    assert await client.expected_output("solver", "fake-model") == 4000  # nine epochs: still the config seed
    await ledger.start_epoch("e9")
    await ledger.settle(await ledger.reserve("e9", "fake-model", 10, 8000, role="solver"), 10, 1009)
    assert await client.expected_output("solver", "fake-model") == round((1004 + 1005) / 2)
    # rooms are not epochs, and another model's history does not count
    assert await ledger.median_output("solver", "other-model") is None
