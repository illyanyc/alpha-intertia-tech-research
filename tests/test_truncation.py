"""Truncation: detection per provider, escalated retry within the caps, and the ledger record."""

import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel

from agentfakes import ledger
from research.api import truncation_summary
from research.models_client import (
    AnthropicProvider,
    JSONRepairFailed,
    ModalModelProvider,
    ModelClient,
    ProviderReply,
    Route,
    Routing,
    parse_json,
    truncation,
)
from research.spend import PriceTable, TruncationRow


class Out(BaseModel):
    answer: int


class Scripted:
    """A provider that replays fixed replies and records the max_tokens of each call."""

    name = "fake"

    def __init__(self, *replies: ProviderReply) -> None:
        self.replies = list(replies)
        self.limits: list[int] = []

    async def complete(self, *, model, system, user, max_tokens):
        self.limits.append(max_tokens)
        return self.replies.pop(0)


def cut(limit: int, *, text: str = "", reasoning_tokens: int = 0, stop: str = "max_tokens") -> ProviderReply:
    return ProviderReply(text=text, input_tokens=100, output_tokens=limit, stop_reason=stop,
                         reasoning_tokens=reasoning_tokens)


def ok(text: str = '{"answer": 7}', out: int = 900) -> ProviderReply:
    return ProviderReply(text=text, input_tokens=100, output_tokens=out, stop_reason="end_turn")


async def make(tmp_path, provider, *, max_tokens=1000, limit=128000, **caps):
    routing = Routing(agents={"solver": Route(model="fake-model", max_tokens=max_tokens)},
                      retries={"json_repair": 2, "truncation": 1}, output_limits={"fake-model": limit})
    return ModelClient(await ledger(tmp_path, **caps), routing, {"fake": provider})


# -- detection, per provider ---------------------------------------------------------------------------

async def test_anthropic_max_tokens_with_hidden_thinking_is_a_length_truncation():
    msg = SimpleNamespace(content=[], stop_reason="max_tokens",
                          usage=SimpleNamespace(input_tokens=1352, output_tokens=4096,
                                                output_tokens_details=SimpleNamespace(thinking_tokens=4096)))

    class Stream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get_final_message(self):
            return msg

    provider = AnthropicProvider("test-key-not-real")
    provider._client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: Stream()))
    reply = await provider.complete(model="claude-sonnet-5-5", system="s", user="u", max_tokens=4096)
    assert reply.text == "" and reply.reasoning_tokens == 4096
    assert truncation(reply, 4096) == "length"


def _modal(body: dict) -> ModalModelProvider:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    client = httpx.AsyncClient(transport=transport)
    return ModalModelProvider("id.secret", {"m": "https://x.modal.direct"}, client=client)


async def test_modal_length_with_only_reasoning_is_detected():
    body = {"choices": [{"finish_reason": "length", "message": {"content": None, "reasoning_content": "step 1..."}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 6000,
                      "completion_tokens_details": {"reasoning_tokens": 6000}}}
    reply = await _modal(body).complete(model="m", system="s", user="u", max_tokens=6000)
    assert reply.text == "" and reply.reasoning_tokens == 6000 and reply.reasoning
    assert truncation(reply, 6000) == "length"


async def test_modal_reasoning_only_reply_on_a_normal_stop_is_detected():
    body = {"choices": [{"finish_reason": "stop", "message": {"content": "", "reasoning_content": "thinking"}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 300, "reasoning_tokens": 300}}
    reply = await _modal(body).complete(model="m", system="s", user="u", max_tokens=6000)
    assert truncation(reply, 6000) == "reasoning_only"


def test_complete_and_empty_replies_are_told_apart():
    assert truncation(ok(), 1000) is None
    assert truncation(ProviderReply(text="", input_tokens=1, output_tokens=0, stop_reason="end_turn"), 1000) == "empty"
    assert truncation(ProviderReply(text="{", input_tokens=1, output_tokens=1000, stop_reason=None), 1000) == "length"


# -- recovery -------------------------------------------------------------------------------------------

async def test_truncated_reply_is_retried_with_an_escalated_limit_and_recorded(tmp_path):
    provider = Scripted(cut(1000, reasoning_tokens=1000), ok())
    mc = await make(tmp_path, provider)
    out = await mc.complete_json("e1", "solver", "sys", "go", Out)
    assert out.answer == 7
    assert provider.limits == [1000, 4000]  # thinking took the whole budget: four times
    rows = await mc.ledger.truncations("e1")
    assert [(r.truncated, r.escalated) for r in reversed(rows)] == [("length", False), (None, True)]
    assert rows[-1].reasoning_tokens == 1000
    b = await mc.ledger.budget("e1")
    assert b.epoch_usd_reserved == 0 and b.epoch_usd_spent > 0


async def test_completion_carries_the_recovery(tmp_path):
    mc = await make(tmp_path, Scripted(cut(1000), ok()))
    completion = await mc.complete("e1", "solver", "sys", "go")
    assert completion.truncation is None
    assert [(t.kind, t.action, t.next_max_tokens) for t in completion.recovered] == [("length", "escalated", 4000)]


async def test_a_cut_off_answer_with_little_thinking_doubles(tmp_path):
    provider = Scripted(cut(1000, text='{"answer": ', reasoning_tokens=100), ok())
    mc = await make(tmp_path, provider)
    await mc.complete("e1", "solver", "sys", "go")
    assert provider.limits == [1000, 2000]


async def test_escalation_never_passes_the_model_limit(tmp_path):
    provider = Scripted(cut(1000), ok())
    mc = await make(tmp_path, provider, limit=1500)
    await mc.complete("e1", "solver", "sys", "go")
    assert provider.limits == [1000, 1500]


async def test_at_the_model_limit_there_is_no_retry(tmp_path):
    provider = Scripted(cut(1000))
    mc = await make(tmp_path, provider, limit=1000)
    completion = await mc.complete("e1", "solver", "sys", "go")
    assert provider.limits == [1000] and completion.truncation == "length"
    assert completion.recovered[-1].action == "at_model_limit"


async def test_caps_refuse_the_escalation_without_failing_the_call(tmp_path):
    # fake-model output is $2/M: 1000 tokens cost $0.002; an epoch cap of $0.003 leaves no room to double.
    provider = Scripted(cut(1000))
    mc = await make(tmp_path, provider, epoch_usd=0.003)
    completion = await mc.complete("e1", "solver", "sys", "go")
    assert provider.limits == [1000] and completion.recovered[-1].action == "refused_by_caps"
    b = await mc.ledger.budget("e1")
    assert b.epoch_usd_reserved == 0 and b.epoch_usd_spent <= 0.003


async def test_one_escalation_then_the_schema_repair_takes_over(tmp_path):
    # Live on 2026-12-10, Sonnet thought through 600 and then 1200 tokens; the repair attempt must not
    # start back at 600.
    provider = Scripted(cut(1000), cut(4000, text='{"answer": ', reasoning_tokens=500), ok())
    mc = await make(tmp_path, provider)
    out = await mc.complete_json("e1", "solver", "sys", "go", Out)
    assert out.answer == 7
    assert provider.limits == [1000, 4000, 8000]  # the repair starts at the next escalation, not at 1000
    assert len([r for r in await mc.ledger.truncations("e1") if r.truncated]) == 2


async def test_reasoning_allowance_rides_on_top_of_the_answer_budget(tmp_path):
    provider = Scripted(ok())
    routing = Routing(agents={"solver": Route(model="fake-model", max_tokens=1000, reasoning_tokens=3000)},
                      output_limits={"fake-model": 128000})
    mc = ModelClient(await ledger(tmp_path), routing, {"fake": provider})
    await mc.complete("e1", "solver", "sys", "go")
    assert provider.limits == [4000]


# -- structured output ----------------------------------------------------------------------------------

def test_parse_json_finds_the_object_inside_prose_or_a_fence():
    assert parse_json('Here you go:\n```json\n{"answer": 1}\n```\nDone.') == {"answer": 1}
    assert parse_json('The result is {"answer": 2} as asked.') == {"answer": 2}


def test_every_priced_model_has_a_real_output_limit():
    routing, prices = Routing.load(), PriceTable.load()
    assert set(prices.models) <= set(routing.output_limits)
    for role in routing.agents:
        assert routing.call_limit(role, routing.agents[role].model) <= routing.output_limit(routing.agents[role].model)
    assert json.dumps(routing.output_limits)


def test_status_summary_counts_hits_recoveries_and_leftovers():
    def row(truncated, escalated):
        return TruncationRow(epoch_id="e", role="solver", model="m", at="t", max_tokens=1, output_tokens=1,
                             reasoning_tokens=0, stop_reason=None, truncated=truncated, escalated=escalated, usd=0.0)

    rows = [row("length", False), row(None, True), row("reasoning_only", False), row("empty", False)]
    assert truncation_summary(rows) == {"hits": 2, "recovered": 1, "unrecovered": 1}


async def test_a_runaway_reply_stops_at_the_escalation_ceiling(tmp_path):
    """Epoch 20261210T181433Z-d1f757: the Lean prover thought through 32k, then 128k twice, with no text ($5.87)."""
    provider = Scripted(*(cut(n, reasoning_tokens=n) for n in (32768, 65536, 65536, 65536)))
    routing = Routing(agents={"solver": Route(model="fake-model", max_tokens=32768)},
                      retries={"json_repair": 2, "truncation": 1, "truncation_max_tokens": 65536},
                      output_limits={"fake-model": 128000})
    mc = ModelClient(await ledger(tmp_path, epoch_usd=50, day_usd=100, month_usd=1000), routing, {"fake": provider})
    with pytest.raises(JSONRepairFailed, match="invalid after 1 attempts"):
        await mc.complete_json("e1", "solver", "sys", "go", Out)
    assert provider.limits == [32768, 65536]  # one escalation to the ceiling, then no paid repair attempts
