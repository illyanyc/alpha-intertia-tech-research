"""Provider billing errors pause normal epochs instead of burning them. On 11 Dec 2026 every epoch from 7:11 AM ET
failed with Anthropic's "Your credit balance is too low" until the account was topped up."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from agentfakes import client, ledger, routing
from research.api import create_app
from research.billing import BillingMonitor, degraded_routing, probe
from research.epoch import DEGRADED_NOTE, EpochRecord, EpochSpec, no_ship
from research.lab.escalation import check_lab_routing
from research.models import EpochDecision, LabRecord
from research.models_client import ProviderReply, Routing
from research.provider_errors import billing_error
from research.queue import EpochManager
from research.spend import PriceTable
from test_dashboard import H, make_runtime, wait_for

CREDIT = ("Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'Your "
          "credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or "
          "purchase credits.'}}")


class Http402(Exception):
    status_code = 402


def test_billing_errors_are_told_from_rate_limits_and_faults():
    assert billing_error(RuntimeError(CREDIT))
    assert billing_error(RuntimeError("insufficient_quota: You exceeded your current quota"))
    assert billing_error(RuntimeError("You have reached your specified API usage limits"))
    assert billing_error(Http402("payment"))
    rate_limit = "rate_limit_error: Number of request tokens has exceeded your per-minute rate"
    assert billing_error(RuntimeError(rate_limit)) is None
    assert billing_error(RuntimeError("overloaded_error")) is None


async def test_a_billing_refusal_trips_the_monitor_and_keeps_its_start_time(tmp_path):
    def refuse(role, system, user):
        raise RuntimeError(CREDIT)

    mc, _ = await client(tmp_path, refuse)
    monitor = BillingMonitor(tmp_path / "provider-billing.json")
    mc.billing = monitor
    with pytest.raises(RuntimeError):
        await mc.complete("e1", "solver", "You are the solver", "go")
    since = monitor.blocked["fake"].since
    with pytest.raises(RuntimeError):
        await mc.complete("e1", "solver", "You are the solver", "go")
    assert monitor.blocked["fake"].since == since and "credit balance" in monitor.blocked["fake"].error
    assert BillingMonitor(tmp_path / "provider-billing.json").is_blocked("fake")  # survives a restart


async def test_other_provider_errors_do_not_trip_it(tmp_path):
    def down(role, system, user):
        raise RuntimeError("provider down")

    mc, _ = await client(tmp_path, down)
    mc.billing = monitor = BillingMonitor(tmp_path / "b.json")
    with pytest.raises(RuntimeError):
        await mc.complete("e1", "solver", "You are the solver", "go")
    assert not monitor.is_blocked()


async def test_probe_keeps_the_block_on_failure_and_clears_it_on_success(tmp_path):
    monitor = BillingMonitor(tmp_path / "b.json")
    monitor.trip("fake", CREDIT)
    led = await ledger(tmp_path)
    answer = {"text": None}

    class Provider:
        name = "fake"

        async def complete(self, *, model, system, user, max_tokens):
            if answer["text"] is None:
                raise RuntimeError(CREDIT)
            return ProviderReply(text=answer["text"], input_tokens=12, output_tokens=1, stop_reason="end_turn")

    provider = Provider()
    assert (await probe(monitor, {"fake": provider}, routing(), led))["fake"].startswith("RuntimeError")
    assert monitor.blocked["fake"].probes == 1
    answer["text"] = "ok"
    assert await probe(monitor, {"fake": provider}, routing(), led) == {"fake": "ok"}
    assert not monitor.is_blocked() and monitor.state.last_cleared is not None
    assert (await led.totals())["day_usd"] > 0  # the probe is charged to the ledger like any call


def test_degraded_routing_uses_open_models_and_keeps_the_lab_rules():
    class Ledger:
        prices = PriceTable.load()

    base = Routing.load()
    deg = degraded_routing(base, Ledger, {"anthropic"})
    providers = {Ledger.prices.models[m].provider for m in deg.models()}
    assert providers == {"modal"}
    assert check_lab_routing(deg) == []
    assert deg.agents["pi"].model == "moonshotai/Kimi-K3.1-Pro"
    assert deg.agents["research"].model == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert base.agents["pi"].model == "claude-fable-5-2"  # the configured routing is untouched


def test_a_degraded_epoch_is_never_a_ship_candidate():
    record = EpochRecord(epoch_id="e1", spec=EpochSpec(corpus="energy-grid", phenomenon="phen", degraded=True),
                         prompt_version=1, git_rev="x", started_at="2026-12-11T12:00:00Z",
                         lab=LabRecord(decision=EpochDecision(decision="ship-candidate", rationale="looks good")))
    no_ship(record)
    assert record.lab.decision.decision == "continue" and "downgraded" in record.lab.decision.rationale
    assert DEGRADED_NOTE in record.lab.notes


class Runner:
    def __init__(self) -> None:
        self.observer = None
        self.ran: list[str] = []

    async def run(self, spec: EpochSpec):
        self.ran.append(spec.epoch_id)


async def test_the_queue_holds_normal_epochs_runs_degraded_ones_and_releases_on_clear(tmp_path):
    blocked = {"on": True}
    runner = Runner()
    mgr = EpochManager(runner, pending_path=tmp_path / "queue.json",
                       hold=lambda s: "provider billing: anthropic" if blocked["on"] and not s.degraded else None)
    mgr.start()
    normal = mgr.submit(EpochSpec(corpus="energy-grid", phenomenon="phen", epoch_id="20261211T120000Z-aaaaaa"))
    explore = mgr.submit(EpochSpec(corpus="energy-grid", phenomenon="phen", epoch_id="20261211T120100Z-bbbbbb",
                                   degraded=True))
    for _ in range(5):
        await asyncio.sleep(0)
    assert runner.ran == [explore.epoch_id]
    assert [s.epoch_id for s in mgr.state().held] == [normal.epoch_id] and mgr.state().queued == []
    assert "aaaaaa" in (tmp_path / "queue.json").read_text()  # a held epoch survives a restart
    blocked["on"] = False
    assert mgr.release_held() == 1
    for _ in range(5):
        await asyncio.sleep(0)
    await mgr.stop()
    assert runner.ran == [explore.epoch_id, normal.epoch_id] and mgr.state().held == []


async def test_status_shows_the_block_and_the_probe_endpoint_releases_held_epochs(tmp_path):
    settings, rt = await make_runtime(tmp_path)
    rt.billing.trip("fake", CREDIT)
    with TestClient(create_app(settings, runtime=rt)) as c:
        s = c.get("/status", headers=H).json()
        assert "credit balance" in s["provider_billing"]["blocked"]["fake"]["error"]
        c.post("/epochs", headers=H, json={"corpus": "energy-grid", "phenomenon": "grid resonance"})
        held = wait_for(c, lambda c: c.get("/status", headers=H).json()["queue"]["held"])
        assert held == 1

        class Ok:
            name = "fake"

            async def complete(self, *, model, system, user, max_tokens):
                return ProviderReply(text="ok", input_tokens=10, output_tokens=1, stop_reason="end_turn")

        real = rt.models.providers["fake"]
        rt.models.providers["fake"] = Ok()
        r = c.post("/providers/billing/probe", headers=H).json()
        rt.models.providers["fake"] = real
        assert r["results"] == {"fake": "ok"} and r["released"] == 1 and r["provider_billing"]["blocked"] == {}
