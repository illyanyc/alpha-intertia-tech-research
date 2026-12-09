"""A lab routing over fake models from distinct families, all served by one scripted provider."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentfakes import Responder, ScriptedProvider, caps
from research.models_client import ModelClient, Routing
from research.spend import ModelPrice, PriceTable, SpendLedger

FAMILIES = {
    "anth-fable": "anthropic", "anth-opus": "anthropic", "anth-sonnet": "anthropic", "anth-haiku": "anthropic",
    "kimi": "moonshot", "glm": "zai", "deepseek": "deepseek",
}


def lab_prices() -> PriceTable:
    return PriceTable(confirmed=True, models={m: ModelPrice(provider="fake", input=1.0, output=2.0) for m in FAMILIES})


def lab_routing(**overrides: Any) -> Routing:
    agents = {
        "pi": "pi", "research": "undergrad", "chat_digest": "undergrad", "solver": "researcher",
        "formalizer": "postdoc_formal", "lean": "postdoc_formal", "modeling": "postdoc_code",
        "engineering": "postdoc_code", "validator_card": "validator_card", "validator_work": "validator_work",
        "review": "faculty_chair", "faculty_reader": "faculty_reader",
    }
    data: dict[str, Any] = {
        "tiers": {
            "pi": {"model": "anth-fable", "fallback": "anth-opus"},
            "researcher": {"model": "anth-opus"},
            "postdoc_formal": {"model": "anth-sonnet"},
            "postdoc_code": {"model": "kimi", "fallback": "anth-sonnet"},
            "undergrad": {"model": "deepseek", "fallback": "anth-haiku"},
            "validator_card": {"model": "kimi"},
            "validator_work": {"model": "anth-sonnet"},
            "faculty_chair": {"model": "anth-sonnet"},
            "faculty_reader": {"model": "glm"},
        },
        "families": FAMILIES,
        "agents": {role: {"tier": tier, "max_tokens": 1000, "expected_output_tokens": 500}
                   for role, tier in agents.items()},
        "retries": {"json_repair": 1, "research_queries": 2, "lean_attempts": 1, "notebook_attempts": 1},
        "lab": {"enabled": True, "pi_decision_hold_usd": 0.01, "faculty_hold_usd": 0.01},
        "escalation": {"tier": "pi", "per_epoch": 1, "min_remaining_usd": 0.0},
    }
    for key, value in overrides.items():
        data[key] = {**data.get(key, {}), **value} if isinstance(value, dict) else value
    return Routing.model_validate(data)


async def lab_client(tmp: Path, respond: Responder, routing: Routing | None = None,
                     **cap_kw: Any) -> tuple[ModelClient, ScriptedProvider]:
    provider = ScriptedProvider("fake", respond)
    ledger = await SpendLedger(lab_prices(), caps(**cap_kw), tmp / "spend.sqlite").open()
    return ModelClient(ledger, routing or lab_routing(), {"fake": provider}), provider
