import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from agentfakes import client
from research.models import MechanismCard
from research.models_client import (
    AnthropicProvider,
    JSONRepairFailed,
    Routing,
    build_providers,
    parse_json,
    schema_block,
)
from research.spend import BudgetExceeded, PriceTable


class Out(BaseModel):
    answer: int


async def test_json_repair_retries_then_succeeds(tmp_path):
    replies = iter(["not json", '```json\n{"answer": 42}\n```'])
    mc, provider = await client(tmp_path, lambda r, s, u: next(replies))
    out = await mc.complete_json("e1", "solver", "You are the solver", "go", Out)
    assert out.answer == 42
    assert len(provider.calls) == 2
    assert "previous reply was rejected" in provider.calls[1]["user"]
    b = await mc.ledger.budget("e1")
    assert b.epoch_usd_reserved == 0 and b.epoch_usd_spent > 0


async def test_json_repair_gives_up(tmp_path):
    mc, provider = await client(tmp_path, lambda r, s, u: "{}")
    with pytest.raises(JSONRepairFailed):
        await mc.complete_json("e1", "solver", "You are the solver", "go", Out)
    assert len(provider.calls) == 3


async def test_spend_cap_stops_calls_before_provider(tmp_path):
    mc, provider = await client(tmp_path, lambda r, s, u: '{"answer": 1}', epoch_usd=0.0001)
    with pytest.raises(BudgetExceeded):
        await mc.complete("e1", "solver", "You are the solver", "go")
    assert provider.calls == []


async def test_provider_error_keeps_reservation_as_spent(tmp_path):
    def boom(r, s, u):
        raise RuntimeError("provider down")

    mc, _ = await client(tmp_path, boom)
    with pytest.raises(RuntimeError):
        await mc.complete("e1", "solver", "You are the solver", "go")
    b = await mc.ledger.budget("e1")
    assert b.epoch_usd_reserved == 0 and b.epoch_usd_spent > 0


async def test_trace_receives_reasoning(tmp_path):
    seen = []
    mc, _ = await client(tmp_path, lambda r, s, u: '{"answer": 1}')

    async def sink(c):
        seen.append(c)

    mc.set_trace(sink)
    await mc.complete("e1", "solver", "You are the solver", "go")
    assert seen[0].reasoning_kind == "summarized" and seen[0].role == "solver"


def test_parse_json_fences():
    assert parse_json('```\n{"a": 1}\n```') == {"a": 1}


def test_shipped_routing_has_prices():
    routing = Routing.load()
    table = PriceTable.load()
    for role, route in routing.agents.items():
        assert route.model in table.models, role


def test_routing_uses_only_anthropic_and_modal():
    routing = Routing.load()
    table = PriceTable.load()
    assert {table.models[m].provider for m in routing.models()} == {"anthropic", "modal"}


def test_build_providers_ignores_missing_keys_and_unknown_providers():
    assert build_providers({"anthropic": None}) == {}
    assert build_providers({"openai": "x", "gemini": "y"}) == {}
    assert set(build_providers({"anthropic": "test-key-not-real"})) == {"anthropic"}


async def test_complete_json_shows_the_schema_and_repair_keeps_it(tmp_path):
    replies = iter(['{"wrong": 1}', '{"answer": 7}'])
    mc, provider = await client(tmp_path, lambda r, s, u: next(replies))
    out = await mc.complete_json("e1", "solver", "You are the solver", "go", Out)
    assert out.answer == 7
    first, second = provider.calls[0]["user"], provider.calls[1]["user"]
    assert "JSON Schema for Out" in first and '"answer"' in first and "required fields: answer" in first
    assert "JSON Schema for Out" in second and "previous reply was rejected" in second


def test_schema_block_names_mechanism_card_fields():
    block = schema_block(MechanismCard)
    for field in ("constraints", "falsifier", "predictions", "prediction_units", "math_claims"):
        assert f'"{field}"' in block


def test_roles_on_modal_reasoning_models_leave_room_for_the_answer():
    cfg = tomllib.loads((Path(__file__).resolve().parents[1] / "config" / "models.toml").read_text())
    tiers = cfg.get("tiers", {})
    prices = PriceTable.load()
    for role, agent in cfg["agents"].items():
        model = agent.get("model") or tiers.get(agent.get("tier"), {}).get("model")
        if model and prices.models[model].provider == "modal" and "DeepSeek" not in model:
            assert agent["max_tokens"] >= 12000, f"{role} on {model}: thinking alone used 6000 tokens"


class _FakeStream:
    def __init__(self, message):
        self.message = message

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get_final_message(self):
        return self.message


async def test_anthropic_provider_streams_large_output_budgets():
    msg = SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking="plan"), SimpleNamespace(type="text", text='{"a": 1}')],
        usage=SimpleNamespace(input_tokens=900, output_tokens=31000), stop_reason="end_turn")
    calls = []

    def stream(**kwargs):
        calls.append(kwargs)
        return _FakeStream(msg)

    provider = AnthropicProvider("test-key-not-real")
    provider._client = SimpleNamespace(messages=SimpleNamespace(stream=stream))
    reply = await provider.complete(model="claude-opus-5-5", system="s", user="u", max_tokens=32000)
    assert calls[0]["max_tokens"] == 32000
    assert reply.text == '{"a": 1}' and reply.reasoning == "plan" and reply.output_tokens == 31000


def test_pi_and_researcher_tier_get_32k_output():
    routing = Routing.load()
    researchers = [role for role, route in routing.agents.items() if route.tier == "researcher"]
    assert researchers
    for role in ("pi", *researchers):
        assert routing.agents[role].max_tokens >= 32000, role
