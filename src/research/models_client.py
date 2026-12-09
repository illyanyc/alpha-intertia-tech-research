"""One client for Claude, Gemini, and OpenAI: spend reservation first, then the provider call.

API keys are passed into the provider objects at startup and never placed in ``os.environ``
(``Settings.from_env`` pops them), so no child process can inherit them.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal, Protocol

from anthropic import AsyncAnthropic
from google import genai
from google.genai import types as genai_types
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

from research.spend import CONFIG_DIR, SpendLedger, estimate_tokens

ReasoningKind = Literal["raw", "summarized", "none"]


class ProviderReply(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    reasoning: str | None = None
    reasoning_kind: ReasoningKind = "none"


class Completion(ProviderReply):
    role: str
    model: str
    provider: str
    cost_usd: float
    attempt: int = 1


class Provider(Protocol):
    name: str

    async def complete(self, *, model: str, system: str, user: str, max_tokens: int) -> ProviderReply: ...


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str) -> None:
        self._client = AsyncAnthropic(api_key=api_key)

    async def complete(self, *, model: str, system: str, user: str, max_tokens: int) -> ProviderReply:
        msg = await self._client.messages.create(
            model=model, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}]
        )
        text = "".join(getattr(b, "text", "") for b in msg.content if b.type == "text")
        thinking = "\n".join(getattr(b, "thinking", "") for b in msg.content if b.type == "thinking")
        return ProviderReply(
            text=text,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
            reasoning=thinking or None,
            reasoning_kind="summarized" if thinking else "none",
        )


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str) -> None:
        self._client = AsyncOpenAI(api_key=api_key)

    async def complete(self, *, model: str, system: str, user: str, max_tokens: int) -> ProviderReply:
        resp = await self._client.responses.create(
            model=model,
            instructions=system,
            input=user,
            max_output_tokens=max_tokens,
            reasoning={"summary": "auto"},
            text={"format": {"type": "json_object"}},
        )
        summaries = [
            s.text for item in resp.output if item.type == "reasoning" for s in (item.summary or [])
        ]
        usage = resp.usage
        return ProviderReply(
            text=resp.output_text,
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            reasoning="\n".join(summaries) or None,
            reasoning_kind="summarized" if summaries else "none",
        )


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str) -> None:
        self._client = genai.Client(api_key=api_key)

    async def complete(self, *, model: str, system: str, user: str, max_tokens: int) -> ProviderReply:
        resp = await self._client.aio.models.generate_content(
            model=model,
            contents=user,
            config=genai_types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=max_tokens,
                response_mime_type="application/json",
                thinking_config=genai_types.ThinkingConfig(include_thoughts=True),
            ),
        )
        parts = resp.candidates[0].content.parts if resp.candidates and resp.candidates[0].content else []
        text = "".join(p.text or "" for p in parts if not p.thought)
        thoughts = "\n".join(p.text or "" for p in parts if p.thought)
        usage = resp.usage_metadata
        out_tokens = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0) if usage else 0
        return ProviderReply(
            text=text,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=out_tokens,
            reasoning=thoughts or None,
            reasoning_kind="summarized" if thoughts else "none",
        )


class Route(BaseModel):
    model: str
    max_tokens: int = Field(gt=0)


class Routing(BaseModel):
    agents: dict[str, Route]
    retries: dict[str, int] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "models.toml") -> Routing:
        return cls.model_validate(tomllib.loads(path.read_text()))

    def retry(self, name: str, default: int) -> int:
        return self.retries.get(name, default)


class JSONRepairFailed(RuntimeError):
    pass


TraceSink = Callable[[Completion], Awaitable[None]]
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def parse_json(text: str) -> object:
    match = _FENCE.match(text)
    return json.loads(match.group(1) if match else text)


class ModelClient:
    def __init__(
        self,
        ledger: SpendLedger,
        routing: Routing,
        providers: dict[str, Provider],
        *,
        trace: TraceSink | None = None,
    ) -> None:
        self.ledger = ledger
        self.routing = routing
        self.providers = providers
        self._trace = trace
        for role, route in routing.agents.items():
            price = ledger.prices.models.get(route.model)
            if price is None:
                raise ValueError(f"agent {role!r} routes to {route.model!r}, which has no price")

    def provider_for(self, role: str) -> tuple[Route, Provider]:
        route = self.routing.agents[role]
        name = self.ledger.prices.models[route.model].provider
        if name not in self.providers:
            raise RuntimeError(f"provider {name!r} for agent {role!r} is not configured (missing API key)")
        return route, self.providers[name]

    def set_trace(self, trace: TraceSink | None) -> None:
        self._trace = trace

    async def complete(self, epoch_id: str, role: str, system: str, user: str, *, attempt: int = 1) -> Completion:
        route, provider = self.provider_for(role)
        reservation = await self.ledger.reserve(
            epoch_id, route.model, estimate_tokens(system) + estimate_tokens(user), route.max_tokens
        )
        try:
            reply = await provider.complete(model=route.model, system=system, user=user, max_tokens=route.max_tokens)
        except BaseException:
            # The request may have been billed; keep the full reservation as spent.
            await self.ledger.settle(reservation, estimate_tokens(system) + estimate_tokens(user), route.max_tokens)
            raise
        cost = await self.ledger.settle(reservation, reply.input_tokens, reply.output_tokens)
        completion = Completion(
            **reply.model_dump(), role=role, model=route.model, provider=provider.name, cost_usd=cost, attempt=attempt
        )
        if self._trace is not None:
            await self._trace(completion)
        return completion

    async def complete_json[T: BaseModel](
        self,
        epoch_id: str,
        role: str,
        system: str,
        user: str,
        schema: type[T],
        *,
        validate: Callable[[T], None] | None = None,
    ) -> T:
        """Call, parse, validate. On a bad reply, retry with the error appended, up to the repair limit."""
        retries = self.routing.retry("json_repair", 2)
        prompt = user
        last_error = ""
        for attempt in range(1, retries + 2):
            completion = await self.complete(epoch_id, role, system, prompt, attempt=attempt)
            try:
                obj = schema.model_validate(parse_json(completion.text))
                if validate is not None:
                    validate(obj)
                return obj
            except (ValueError, ValidationError) as exc:
                last_error = str(exc)[:1500]
                prompt = (
                    f"{user}\n\nYour previous reply was rejected:\n{last_error}\n"
                    f"Return only JSON matching {schema.__name__}."
                )
        raise JSONRepairFailed(f"{role}: {schema.__name__} invalid after {retries + 1} attempts: {last_error}")


def build_providers(keys: dict[str, str | None]) -> dict[str, Provider]:
    """Instantiate a provider for every key that is present."""
    factories: dict[str, Callable[[str], Provider]] = {
        "anthropic": AnthropicProvider,
        "openai": OpenAIProvider,
        "gemini": GeminiProvider,
    }
    return {name: factories[name](key) for name, key in keys.items() if key}
