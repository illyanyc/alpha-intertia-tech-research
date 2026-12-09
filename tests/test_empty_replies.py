"""Empty structured replies: tell a too-small output budget from an empty provider reply, and keep the
referee reservation large enough for a full RefereeReply."""

import json

import httpx
import pytest
from pydantic import BaseModel, Field

from agentfakes import ledger
from research.models import RefereeReply
from research.models_client import (
    JSONRepairFailed,
    ModalModelProvider,
    ModelClient,
    ProviderReply,
    Route,
    Routing,
    max_json_tokens,
)
from research.spend import BudgetExceeded

ROLE = "validator_card"


class Scripted:
    name = "fake"

    def __init__(self, *replies: ProviderReply) -> None:
        self.replies = list(replies)
        self.max_tokens: list[int] = []

    async def complete(self, *, model: str, system: str, user: str, max_tokens: int) -> ProviderReply:
        self.max_tokens.append(max_tokens)
        return self.replies.pop(0)


def make_client(led, provider, **route) -> ModelClient:
    routing = Routing(agents={ROLE: Route(model="fake-model", **route)}, retries={"json_repair": 2})
    return ModelClient(led, routing, {"fake": provider})


def empty(stop: str | None, out: int) -> ProviderReply:
    return ProviderReply(text="", input_tokens=10, output_tokens=out, reasoning="r" * 50, stop_reason=stop)


async def test_empty_output_at_the_limit_says_the_budget_is_too_small(tmp_path):
    provider = Scripted(empty("length", 1000), empty("max_tokens", 1000), empty(None, 1000))
    mc = make_client(await ledger(tmp_path), provider, max_tokens=1000)
    with pytest.raises(JSONRepairFailed) as info:
        await mc.complete_json("e1", ROLE, "s", "u", RefereeReply)
    message = str(info.value)
    assert "Expecting value" not in message
    assert message.count("empty output: stopped at the output limit") == 3
    assert "stop_reason=length, 1000 of 1000 output tokens" in message and "budget is too small" in message
    attempts = info.value.attempts
    assert [a.stop_reason for a in attempts] == ["length", "max_tokens", None]
    assert all(a.empty and a.output_tokens == 1000 and a.max_tokens == 1000 for a in attempts)


async def test_empty_provider_reply_is_named_as_such(tmp_path):
    provider = Scripted(empty("stop", 0), empty("stop", 0), empty("stop", 0))
    mc = make_client(await ledger(tmp_path), provider, max_tokens=1000)
    with pytest.raises(JSONRepairFailed) as info:
        await mc.complete_json("e1", ROLE, "s", "u", RefereeReply)
    assert "empty output from the provider (stop_reason=stop, 0 of 1000 output tokens)" in str(info.value)
    assert "budget is too small" not in str(info.value)


async def test_invalid_but_non_empty_reply_keeps_the_parser_error(tmp_path):
    bad = ProviderReply(text='{"verdict": "maybe"}', input_tokens=1, output_tokens=5, stop_reason="end_turn")
    mc = make_client(await ledger(tmp_path), Scripted(bad, bad, bad), max_tokens=1000)
    with pytest.raises(JSONRepairFailed) as info:
        await mc.complete_json("e1", ROLE, "s", "u", RefereeReply)
    assert "verdict" in str(info.value) and not info.value.attempts[0].empty


async def test_stop_reason_reaches_the_trace(tmp_path):
    seen = []
    ok = ProviderReply(text='{"verdict": "accept"}', input_tokens=1, output_tokens=5, stop_reason="end_turn")
    mc = make_client(await ledger(tmp_path), Scripted(ok), max_tokens=1000)

    async def trace(c):
        seen.append(c)

    mc.set_trace(trace)
    await mc.complete_json("e1", ROLE, "s", "u", RefereeReply)
    assert seen[0].stop_reason == "end_turn" and seen[0].max_tokens == 1000


async def test_modal_provider_reports_finish_reason():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "", "reasoning_content": "thinking"},
                                                      "finish_reason": "length"}],
                                         "usage": {"prompt_tokens": 9, "completion_tokens": 4000}})

    p = ModalModelProvider("id.secret", {"m": "https://x.modal.run"},
                           client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    reply = await p.complete(model="m", system="s", user="u", max_tokens=4000)
    assert reply.stop_reason == "length" and reply.text == "" and reply.output_tokens == 4000


async def test_min_output_floor_holds_against_the_clamp_and_the_measured_median(tmp_path):
    # $2/M output on the fake model: a $0.01 epoch fits 5000 output tokens, below max_tokens.
    led = await ledger(tmp_path, epoch_usd=0.01)
    ok = ProviderReply(text='{"verdict": "accept"}', input_tokens=1, output_tokens=5)
    provider = Scripted(ok)
    mc = make_client(led, provider, max_tokens=8000, expected_output_tokens=500, min_output_tokens=4000)
    assert await mc.expected_output(ROLE, "fake-model") == 4000
    await mc.complete("e1", ROLE, "s", "u")
    assert 4000 <= provider.max_tokens[0] < 8000  # clamped, but never below the floor
    tight = make_client(await ledger(tmp_path / "b", epoch_usd=0.006), Scripted(ok), max_tokens=8000,
                        min_output_tokens=4000)
    with pytest.raises(BudgetExceeded):  # refuse rather than clamp under the floor
        await tight.complete("e2", ROLE, "s", "u")


def test_route_rejects_a_floor_above_max_tokens():
    with pytest.raises(ValueError):
        Route(model="m", max_tokens=100, min_output_tokens=200)


def test_max_json_tokens_bounds_a_full_referee_reply():
    full = RefereeReply(verdict="reject", summary="s" * 2000,
                        objections=[{"target": "t" * 512, "text": "x" * 2000} for _ in range(20)])
    assert max_json_tokens(RefereeReply) * 3 >= len(full.model_dump_json().encode())

    class Unbounded(BaseModel):
        text: str

    class Bounded(BaseModel):
        items: list[str] = Field(max_length=2)

    with pytest.raises(ValueError):
        max_json_tokens(Unbounded)
    with pytest.raises(ValueError):
        max_json_tokens(Bounded)  # the strings inside are unbounded


def test_shipped_referee_roles_reserve_a_full_referee_reply():
    routing = Routing.load()
    need = max_json_tokens(RefereeReply)
    for role in ("validator_card", "validator_work"):
        route = routing.agents[role]
        assert route.min_output_tokens and route.min_output_tokens >= need, role
        assert route.expected_output_tokens >= route.min_output_tokens <= route.max_tokens
    # Kimi reasons before it answers: leave room for thinking on top of the full reply.
    assert routing.agents["validator_card"].min_output_tokens >= need + 6000
    assert json.loads(RefereeReply(verdict="accept").model_dump_json())["verdict"] == "accept"
