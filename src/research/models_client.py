"""One model client: spend reservation first, then the provider call.

Providers: Anthropic (Claude, including Fable) through its SDK, and open models on Modal's
per-token Model APIs through a small ``httpx`` client. No Gemini or OpenAI code.

Routing is two-level and lives in ``config/models.toml``: each agent names a tier, each tier names a
model (and an optional fallback). Changing the model behind a tier is a config edit.

Each call reserves input at the input rate plus the agent's expected output at the output rate, and
is sent with the ``max_tokens`` the ledger clamped so that its worst case fits every cap. The
expected output comes from config until the agent has ten epochs of settled calls on that model;
after that it is the measured median.

API keys are passed into the provider objects at startup and never placed in ``os.environ``
(``Settings.from_env`` pops them), so no child process can inherit them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import tomllib
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from anthropic import AsyncAnthropic
from pydantic import BaseModel, Field, ValidationError, model_validator

from research.lab.settings import EscalationSettings, LabSettings, LeanBatchSettings
from research.provider_errors import billing_error
from research.spend import CONFIG_DIR, Reservation, SpendError, SpendLedger, estimate_tokens

log = logging.getLogger("research.models_client")

ReasoningKind = Literal["raw", "summarized", "none"]
# length: stopped at the output limit. reasoning_only: no answer text, only reasoning (the budget went to
# thinking). empty: no text and no reasoning on a normal stop (a provider fault; not a budget problem).
TruncationKind = Literal["length", "reasoning_only", "empty"]
TruncationAction = Literal["escalated", "refused_by_caps", "at_model_limit", "retries_used"]
MEASURED_AFTER_EPOCHS = 10


class ProviderReply(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    reasoning: str | None = None
    reasoning_kind: ReasoningKind = "none"
    stop_reason: str | None = None  # as the provider reports it: end_turn, max_tokens, stop, length, ...
    reasoning_tokens: int = 0  # part of output_tokens the provider reports as reasoning/thinking


class Truncation(BaseModel):
    """One reply that hit its budget, and what the client did about it."""

    kind: TruncationKind
    model: str
    max_tokens: int
    output_tokens: int
    reasoning_tokens: int
    stop_reason: str | None
    action: TruncationAction
    next_max_tokens: int | None = None


class Completion(ProviderReply):
    role: str
    model: str
    provider: str
    cost_usd: float
    attempt: int = 1
    max_tokens: int = 0
    truncation: TruncationKind | None = None  # of this reply, after any recovery
    recovered: list[Truncation] = Field(default_factory=list)  # earlier replies in this call that hit the limit


class Provider(Protocol):
    name: str

    async def complete(self, *, model: str, system: str, user: str, max_tokens: int) -> ProviderReply: ...


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str) -> None:
        self._client = AsyncAnthropic(api_key=api_key)

    async def complete(self, *, model: str, system: str, user: str, max_tokens: int) -> ProviderReply:
        # Streamed: the SDK refuses a non-streaming request whose max_tokens could run past 10 minutes
        # (about 21k tokens).
        async with self._client.messages.stream(
            model=model, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}]
        ) as stream:
            msg = await stream.get_final_message()
        text = "".join(getattr(b, "text", "") for b in msg.content if b.type == "text")
        thinking = "\n".join(getattr(b, "thinking", "") for b in msg.content if b.type == "thinking")
        # Claude 5.x thinks adaptively (it cannot be turned off or capped separately) and may omit the
        # thinking text; usage still counts it, inside output_tokens.
        details = getattr(msg.usage, "output_tokens_details", None)
        return ProviderReply(
            text=text,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
            reasoning=thinking or None,
            reasoning_kind="summarized" if thinking else "none",
            stop_reason=msg.stop_reason,
            reasoning_tokens=int(getattr(details, "thinking_tokens", 0) or 0),
        )


# Replies are streamed, so a long reasoning reply is fine while tokens keep arriving; a request that goes
# silent is hung and is retried. A server that ignores ``stream`` answers with one JSON body inside the
# client's read timeout.
MODAL_TIMEOUT = httpx.Timeout(connect=30.0, read=1800.0, write=60.0, pool=60.0)
MODAL_HEADERS_S = 600.0
MODAL_IDLE_S = 180.0
# A timeout, dropped connection, or 429/5xx (Modal preemption, cold start) is retried before it fails the epoch.
TRANSIENT_DELAYS_S = (5.0, 30.0)
TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504})


def chat_completions_url(service_url: str) -> str:
    base = service_url.rstrip("/")
    return base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")


class ModalModelProvider:
    """Open models on Modal's per-token Model APIs (Chat Completions) over ``httpx``.

    Each Model API (one per model, ``modal endpoint create --shared --model <id>``) has its own service
    URL. Requests authenticate with a Modal Proxy Token sent as ``Bearer <token id>.<token secret>``."""

    name = "modal"

    def __init__(self, proxy_token: str, service_urls: dict[str, str], *,
                 client: httpx.AsyncClient | None = None,
                 retry_delays_s: tuple[float, ...] = TRANSIENT_DELAYS_S) -> None:
        self._urls = {model: chat_completions_url(url) for model, url in service_urls.items()}
        self._headers = {"Authorization": f"Bearer {proxy_token}"}
        self._client = client or httpx.AsyncClient(timeout=MODAL_TIMEOUT)
        self._retry_delays_s = retry_delays_s

    async def complete(self, *, model: str, system: str, user: str, max_tokens: int) -> ProviderReply:
        url = self._urls.get(model)
        if url is None:
            raise RuntimeError(f"no Modal Model API URL for {model!r}; add it to MODAL_MODEL_API_URLS")
        body = {"model": model, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        for delay in (*self._retry_delays_s, None):
            try:
                return await self._stream(url, body)
            except TransientReply as exc:
                if delay is None:
                    raise exc.cause from None
                log.warning("%s on Modal: %s; retrying in %gs", model, exc, delay)
            await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    async def _stream(self, url: str, body: dict[str, Any]) -> ProviderReply:
        """One streamed request. Silence longer than ``MODAL_IDLE_S`` mid-reply, or no response headers within
        ``MODAL_HEADERS_S``, is a hung request (11 Dec 2026: two 30-minute waits on one Kimi call)."""
        try:
            async with asyncio.timeout(MODAL_HEADERS_S):
                cm = self._client.stream("POST", url, headers=self._headers, json=body)
                resp = await cm.__aenter__()
        except (TimeoutError, httpx.TimeoutException, httpx.TransportError) as exc:
            raise TransientReply(type(exc).__name__, exc) from exc
        try:
            if resp.status_code in TRANSIENT_STATUS:
                raise TransientReply(f"HTTP {resp.status_code}",
                                     httpx.HTTPStatusError(f"HTTP {resp.status_code}", request=resp.request,
                                                           response=resp))
            if resp.status_code >= 400:
                await resp.aread()
                resp.raise_for_status()
            if "text/event-stream" not in resp.headers.get("content-type", ""):
                return chat_reply(json.loads(await resp.aread()))
            return await self._read_events(resp)
        except (TimeoutError, httpx.TimeoutException, httpx.TransportError) as exc:
            raise TransientReply(type(exc).__name__, exc) from exc
        finally:
            await cm.__aexit__(None, None, None)

    @staticmethod
    async def _read_events(resp: httpx.Response) -> ProviderReply:
        text, reasoning, finish, usage = [], [], None, {}
        lines = resp.aiter_lines()
        while True:
            try:
                async with asyncio.timeout(MODAL_IDLE_S):
                    line = await anext(lines)
            except StopAsyncIteration:
                break
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                text.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
                finish = choice.get("finish_reason") or finish
        joined = "".join(reasoning) or None
        details = usage.get("completion_tokens_details") or {}
        return ProviderReply(
            text="".join(text),
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            reasoning=joined,
            reasoning_kind="raw" if joined else "none",
            stop_reason=finish,
            reasoning_tokens=int(details.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0),
        )


class TransientReply(Exception):
    """A Modal request worth retrying: a timeout, a dropped connection, a hang, or a 429/5xx."""

    def __init__(self, what: str, cause: BaseException) -> None:
        super().__init__(what)
        self.cause = cause


def chat_reply(body: dict[str, Any]) -> ProviderReply:
    """A non-streamed Chat Completions body (a server that ignores ``stream``)."""
    choice = body["choices"][0]
    message = choice["message"]
    usage = body.get("usage") or {}
    reasoning = message.get("reasoning_content") or None
    details = usage.get("completion_tokens_details") or {}
    return ProviderReply(
        text=message.get("content") or "",
        input_tokens=int(usage.get("prompt_tokens", 0)),
        output_tokens=int(usage.get("completion_tokens", 0)),
        reasoning=reasoning,
        reasoning_kind="raw" if reasoning else "none",
        stop_reason=choice.get("finish_reason"),
        reasoning_tokens=int(details.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0),
    )


class Tier(BaseModel):
    model: str
    fallback: str | None = None
    description: str = ""


class Route(BaseModel):
    model: str = ""
    tier: str | None = None
    max_tokens: int = Field(gt=0)
    expected_output_tokens: int | None = Field(default=None, gt=0)
    # Floor for the expected output and for the ledger's clamp: a reasoning model given less than
    # this spends it all thinking and returns empty content.
    min_output_tokens: int | None = Field(default=None, gt=0)
    # Reasoning allowance on top of max_tokens (the answer budget), for models whose thinking counts
    # against the same output limit. The call is sent with max_tokens + reasoning_tokens.
    reasoning_tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _bounded(self) -> Route:
        if self.expected_output_tokens is not None and self.expected_output_tokens > self.max_tokens:
            raise ValueError("expected_output_tokens cannot exceed max_tokens")
        if self.min_output_tokens is not None and self.min_output_tokens > self.max_tokens:
            raise ValueError("min_output_tokens cannot exceed max_tokens")
        return self


class Routing(BaseModel):
    tiers: dict[str, Tier] = Field(default_factory=dict)
    families: dict[str, str] = Field(default_factory=dict)
    agents: dict[str, Route]
    retries: dict[str, int] = Field(default_factory=dict)
    # The provider's real per-call output limit for each model; a truncated reply is retried up to it.
    output_limits: dict[str, int] = Field(default_factory=dict)
    lab: LabSettings = Field(default_factory=LabSettings)
    escalation: EscalationSettings = Field(default_factory=EscalationSettings)
    lean_batch: LeanBatchSettings = Field(default_factory=LeanBatchSettings)
    # tier -> open model for exploratory epochs while a provider is blocked for billing (research.billing).
    degraded: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _resolve_tiers(self) -> Routing:
        for role, route in self.agents.items():
            if route.tier is None:
                if not route.model:
                    raise ValueError(f"agent {role!r} needs a tier or a model")
                continue
            if route.tier not in self.tiers:
                raise ValueError(f"agent {role!r} names unknown tier {route.tier!r}")
            if route.model and route.model != self.tiers[route.tier].model:
                raise ValueError(f"agent {role!r}: set the model on tier {route.tier!r}, not on the agent")
            route.model = self.tiers[route.tier].model
        if self.escalation.per_epoch and self.tiers and self.escalation.tier not in self.tiers:
            raise ValueError(f"escalation tier {self.escalation.tier!r} is not a tier")
        return self

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "models.toml") -> Routing:
        return cls.model_validate(tomllib.loads(path.read_text()))

    def retry(self, name: str, default: int) -> int:
        return self.retries.get(name, default)

    def output_limit(self, model: str) -> int | None:
        """The most a truncation retry may ask for: the model's real limit, lowered by
        ``retries.truncation_max_tokens`` (a reply that thinks past that rarely finishes; epoch
        20261210T181433Z-d1f757's Lean prover spent 128k tokens twice with no text)."""
        limit = self.output_limits.get(model)
        cap = self.retries.get("truncation_max_tokens")
        return min(limit, cap) if limit and cap else limit or cap

    def call_limit(self, role: str, model: str) -> int:
        """max_tokens for the call: the answer budget plus any reasoning allowance, within the model's limit."""
        route = self.agents[role]
        limit = route.max_tokens + (route.reasoning_tokens or 0)
        ceiling = self.output_limit(model)
        return min(limit, ceiling) if ceiling else limit

    def family(self, model: str) -> str | None:
        """Model family for the independence rule; None (unknown) never counts as independent."""
        return self.families.get(model)

    def tier_of(self, role: str) -> Tier | None:
        tier = self.agents[role].tier
        return self.tiers.get(tier) if tier else None

    def fallback(self, role: str) -> str | None:
        tier = self.tier_of(role)
        return tier.fallback if tier else None

    def escalation_model(self) -> str | None:
        tier = self.tiers.get(self.escalation.tier)
        return tier.model if tier else None

    def models(self) -> set[str]:
        out = {r.model for r in self.agents.values()}
        for tier in self.tiers.values():
            out.add(tier.model)
            if tier.fallback:
                out.add(tier.fallback)
        return out


LENGTH_STOPS = frozenset({"max_tokens", "length", "max_output_tokens"})
NORMAL_STOPS = frozenset({"end_turn", "stop", "stop_sequence", "tool_use", "tool_calls"})
ESCALATE = frozenset({"length", "reasoning_only"})


def truncation(reply: ProviderReply, max_tokens: int) -> TruncationKind | None:
    """How a reply fell short of a complete answer, if it did. Anthropic says max_tokens, Chat
    Completions says length; a reasoning model can also stop with only reasoning and no answer."""
    if reply.stop_reason in LENGTH_STOPS:
        return "length"
    if reply.stop_reason not in NORMAL_STOPS and max_tokens and reply.output_tokens >= max_tokens:
        return "length"
    if not reply.text.strip():
        return "reasoning_only" if (reply.reasoning or reply.reasoning_tokens) else "empty"
    return None


def escalated_limit(max_tokens: int, reply: ProviderReply, answer_budget: int, ceiling: int | None) -> int:
    """The retry's output limit: what the reply used plus a full answer budget, and at least double the
    last limit, or four times when thinking took the budget (no answer text, or reasoning at least half
    of the output): Claude 5.x measured 4-6k thinking tokens on a 6-8k formalizer reply. Never above the
    model's real limit."""
    reasoning_bound = not reply.text.strip() or reply.reasoning_tokens * 2 >= reply.output_tokens
    want = max((4 if reasoning_bound else 2) * max_tokens, reply.output_tokens + answer_budget)
    return min(want, ceiling) if ceiling else max_tokens


class AttemptFailure(BaseModel):
    attempt: int
    model: str
    error: str
    empty: bool
    stop_reason: str | None
    output_tokens: int
    max_tokens: int
    reasoning_chars: int = 0


class JSONRepairFailed(RuntimeError):
    def __init__(self, message: str, attempts: list[AttemptFailure] | None = None) -> None:
        super().__init__(message)
        self.attempts = attempts or []


def describe_failure(completion: Completion, error: str) -> AttemptFailure:
    """Tell a too-small output budget (empty, stopped at the limit) from an empty provider reply."""
    empty = not completion.text.strip()
    if empty:
        budget = f"{completion.output_tokens} of {completion.max_tokens} output tokens"
        if completion.stop_reason in LENGTH_STOPS or (completion.max_tokens and
                                                      completion.output_tokens >= completion.max_tokens):
            error = (f"empty output: stopped at the output limit (stop_reason={completion.stop_reason}, {budget}, "
                     f"{len(completion.reasoning or '')} reasoning chars); the output budget is too small")
        else:
            error = f"empty output from the provider (stop_reason={completion.stop_reason}, {budget})"
    elif completion.truncation == "length":
        error = (f"{error} (the reply was cut off at the output limit: {completion.output_tokens} of "
                 f"{completion.max_tokens} tokens, after {len(completion.recovered)} escalated retry)")
    return AttemptFailure(attempt=completion.attempt, model=completion.model, error=error[:1500], empty=empty,
                          stop_reason=completion.stop_reason, output_tokens=completion.output_tokens,
                          max_tokens=completion.max_tokens, reasoning_chars=len(completion.reasoning or ""))


TraceSink = Callable[[Completion], Awaitable[None]]


class BillingSink(Protocol):
    def trip(self, provider: str, error: str) -> None: ...
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)
_INNER_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.S)


def parse_json(text: str) -> object:
    """The reply's JSON: the whole text, a fenced block, or the outermost object inside prose."""
    match = _FENCE.match(text)
    body = match.group(1) if match else text
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        inner = _INNER_FENCE.search(text)
        if inner:
            return json.loads(inner.group(1))
        start, end = text.find("{"), text.rfind("}")
        if 0 <= start < end:
            return json.loads(text[start:end + 1])
        raise


class ModelClient:
    def __init__(
        self,
        ledger: SpendLedger,
        routing: Routing,
        providers: dict[str, Provider],
        *,
        trace: TraceSink | None = None,
        billing: BillingSink | None = None,
    ) -> None:
        self.ledger = ledger
        self.routing = routing
        self.providers = providers
        self._trace = trace
        self.billing = billing
        for model in sorted(routing.models()):
            if model not in ledger.prices.models:
                raise ValueError(f"routing names {model!r}, which has no price in config/prices.toml")

    def allowed_models(self, role: str) -> set[str]:
        """The routed model, its tier fallback, and the escalation tier's model."""
        route = self.routing.agents[role]
        return {m for m in (route.model, self.routing.fallback(role), self.routing.escalation_model()) if m}

    def provider_for(self, role: str, model: str | None = None) -> tuple[Route, str, Provider]:
        route = self.routing.agents[role]
        chosen = model or route.model
        if chosen not in self.allowed_models(role):
            raise ValueError(f"agent {role!r} cannot run on {chosen!r}")
        name = self.ledger.prices.models[chosen].provider
        if name not in self.providers:
            raise RuntimeError(f"provider {name!r} for agent {role!r} is not configured (missing API key)")
        return route, chosen, self.providers[name]

    def set_trace(self, trace: TraceSink | None) -> None:
        self._trace = trace

    async def expected_output(self, role: str, model: str) -> int:
        route = self.routing.agents[role]
        measured = await self.ledger.median_output(role, model, min_epochs=MEASURED_AFTER_EPOCHS)
        expected = measured if measured is not None else (route.expected_output_tokens or route.max_tokens)
        return min(max(expected, route.min_output_tokens or 0), route.max_tokens)

    async def complete(
        self,
        epoch_id: str,
        role: str,
        system: str,
        user: str,
        *,
        attempt: int = 1,
        model: str | None = None,
        epoch_cap: float | None = None,
        min_tokens: int | None = None,
    ) -> Completion:
        """One provider call under a spend reservation. A reply cut off at its output limit (or one with
        only reasoning) is retried with an escalated limit, through a new reservation, so the caps still
        hold; every reply that hit its limit is recorded in the spend ledger and on the completion.
        ``min_tokens`` raises the starting limit (a repair retry after a reply that was still cut off)."""
        route, chosen, provider = self.provider_for(role, model)
        input_tokens = estimate_tokens(system) + estimate_tokens(user)
        limit = self.routing.call_limit(role, chosen)
        if min_tokens and min_tokens > limit:
            ceiling = self.routing.output_limit(chosen)
            limit = min(min_tokens, ceiling) if ceiling else limit
        expected = await self.expected_output(role, chosen)
        reservation = await self.ledger.reserve(
            epoch_id, chosen, input_tokens, limit, expected_output_tokens=expected, role=role, epoch_cap=epoch_cap,
        )
        recovered: list[Truncation] = []
        while True:
            completion = await self._call(epoch_id, role, chosen, provider, system, user, reservation,
                                          input_tokens, attempt=attempt, recovered=recovered)
            kind = completion.truncation
            if kind not in ESCALATE:
                return completion
            event = Truncation(kind=kind, model=chosen, max_tokens=completion.max_tokens,
                               output_tokens=completion.output_tokens, reasoning_tokens=completion.reasoning_tokens,
                               stop_reason=completion.stop_reason, action="retries_used")
            if len(recovered) >= self.routing.retry("truncation", 1):
                return self._note(completion, recovered, event)
            target = escalated_limit(completion.max_tokens, completion, route.max_tokens,
                                     self.routing.output_limit(chosen))
            if target <= completion.max_tokens:
                return self._note(completion, recovered, event.model_copy(update={"action": "at_model_limit"}))
            try:
                reservation = await self.ledger.reserve(
                    epoch_id, chosen, input_tokens, target, role=role, epoch_cap=epoch_cap,
                    expected_output_tokens=min(target, max(expected, completion.output_tokens)),
                )
            except SpendError:
                return self._note(completion, recovered, event.model_copy(update={"action": "refused_by_caps"}))
            if reservation.max_tokens <= completion.max_tokens:  # the caps clamped it back down
                await self.ledger.release(reservation)
                return self._note(completion, recovered, event.model_copy(update={"action": "refused_by_caps"}))
            recovered.append(event.model_copy(update={"action": "escalated",
                                                      "next_max_tokens": reservation.max_tokens}))
            log.warning("%s on %s: %s at %d of %d output tokens (%d reasoning); retrying with %d", role, chosen,
                        kind, completion.output_tokens, completion.max_tokens, completion.reasoning_tokens,
                        reservation.max_tokens)

    @staticmethod
    def _note(completion: Completion, recovered: list[Truncation], event: Truncation) -> Completion:
        log.warning("%s on %s: %s not recovered (%s)", completion.role, completion.model, event.kind, event.action)
        return completion.model_copy(update={"recovered": [*recovered, event]})

    async def _call(self, epoch_id: str, role: str, model: str, provider: Provider, system: str, user: str,
                    reservation: Reservation, input_tokens: int, *, attempt: int,
                    recovered: list[Truncation]) -> Completion:
        try:
            reply = await provider.complete(model=model, system=system, user=user, max_tokens=reservation.max_tokens)
        except BaseException as exc:
            # The request may have been billed; keep the worst case as spent.
            await self.ledger.settle(reservation, input_tokens, reservation.max_tokens)
            if self.billing is not None and isinstance(exc, Exception) and (message := billing_error(exc)):
                self.billing.trip(provider.name, message)
            raise
        if reply.output_tokens > reservation.max_tokens:
            log.warning("%s on %s returned %d output tokens over its limit %d", role, model,
                        reply.output_tokens, reservation.max_tokens)
        kind = truncation(reply, reservation.max_tokens)
        cost = await self.ledger.settle(reservation, reply.input_tokens, reply.output_tokens,
                                        stop_reason=reply.stop_reason, truncated=kind,
                                        reasoning_tokens=reply.reasoning_tokens, escalated=bool(recovered))
        completion = Completion(
            **reply.model_dump(), role=role, model=model, provider=provider.name, cost_usd=cost, attempt=attempt,
            max_tokens=reservation.max_tokens, truncation=kind, recovered=list(recovered),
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
        model: str | None = None,
        fill: dict[str, Any] | None = None,
    ) -> T:
        """Call, parse, validate. On a bad reply, retry with the error appended, up to the repair limit.

        The model is shown the exact JSON Schema of ``schema``: a prompt that only names the model
        ("Return JSON matching MechanismCard") lets it guess field names and types. ``fill`` holds
        fields the runner already knows (a card's corpus and phenomenon); they override the reply's.
        A repair attempt sees its previous reply and the exact missing fields, so it fixes that object
        instead of rewriting it and dropping others.
        """
        retries = self.routing.retry("json_repair", 2)
        shape = schema_block(schema)
        prompt = f"{user}\n\n{shape}"
        failures: list[AttemptFailure] = []
        floor: int | None = None
        for attempt in range(1, retries + 2):
            completion = await self.complete(epoch_id, role, system, prompt, attempt=attempt, model=model,
                                             min_tokens=floor)
            if completion.truncation in ESCALATE:
                ceiling = self.routing.output_limit(completion.model)
                if ceiling and completion.max_tokens >= ceiling:
                    # Cut off at the ceiling: another attempt would pay for the same runaway reply.
                    failures.append(describe_failure(completion, "cut off at the escalation ceiling"))
                    break
                # Still cut off after its own escalation: the repair attempt starts where the next
                # escalation would have gone, rather than back at the route's budget.
                floor = escalated_limit(completion.max_tokens, completion, self.routing.agents[role].max_tokens,
                                        ceiling)
            try:
                data = parse_json(completion.text)
                if fill and isinstance(data, dict):
                    data = {**data, **fill}
                obj = schema.model_validate(data)
                if validate is not None:
                    validate(obj)
                return obj
            except (ValueError, ValidationError) as exc:
                failure = describe_failure(completion, str(exc))
                failures.append(failure)
                log.warning("%s attempt %d on %s: %s", role, attempt, completion.model, failure.error)
                prompt = repair_prompt(user, shape, schema.__name__, failure.error, completion.text, exc)
        detail = "; ".join(f"attempt {f.attempt}: {f.error}" for f in failures)
        raise JSONRepairFailed(f"{role}: {schema.__name__} invalid after {len(failures)} attempts: {detail}"[:4000],
                               failures)


REPAIR_ECHO_CHARS = 12_000


def repair_prompt(user: str, shape: str, name: str, error: str, previous: str, exc: Exception) -> str:
    """The retry prompt: the task, the schema, the rejection, the exact missing fields, and the previous
    reply to correct (models asked to "return the object again" drop fields they had)."""
    missing = sorted({str(e["loc"][0]) for e in exc.errors() if e.get("type") == "missing" and e.get("loc")}) \
        if isinstance(exc, ValidationError) else []
    parts = [user, shape, f"Your previous reply was rejected:\n{error}"]
    if missing:
        parts.append(f"Missing required fields: {', '.join(missing)}. Add them; keep every field you already had.")
    if previous.strip():
        parts.append(f"Your previous reply, to correct rather than rewrite:\n{previous[:REPAIR_ECHO_CHARS]}")
    parts.append(f"Return only JSON matching {name}, with every required field.")
    return "\n\n".join(parts)


def max_json_tokens(schema: type[BaseModel]) -> int:
    """Tokens (at the ledger's estimate) of the largest JSON a bounded model can validate as: every
    list at max_length, every string at max_length, the longest literal. Raises on an unbounded field."""

    def size(node: dict[str, Any], defs: dict[str, Any]) -> int:
        if "$ref" in node:
            return size(defs[node["$ref"].rsplit("/", 1)[-1]], defs)
        if "enum" in node:
            return max(len(json.dumps(v)) for v in node["enum"])
        if "const" in node:
            return len(json.dumps(node["const"]))
        if "anyOf" in node:
            return max(size(n, defs) for n in node["anyOf"])
        kind = node.get("type")
        if kind == "object":
            props = node.get("properties", {})
            return 2 + sum(len(json.dumps(k)) + 2 + size(v, defs) for k, v in props.items()) + len(props)
        if kind == "array":
            if "maxItems" not in node:
                raise ValueError("unbounded list")
            return 2 + node["maxItems"] * (size(node["items"], defs) + 1)
        if kind == "string":
            if "maxLength" not in node:
                raise ValueError("unbounded string")
            return 2 + node["maxLength"]
        if kind in ("integer", "number"):
            return 24
        if kind == "boolean":
            return 5
        if kind == "null":
            return 4
        raise ValueError(f"cannot bound JSON type {kind!r}")

    js = schema.model_json_schema()
    return estimate_tokens("x" * size(js, js.get("$defs", {})))


def schema_block(schema: type[BaseModel]) -> str:
    """The JSON Schema the reply must validate against, compact, with the required fields named."""
    js = schema.model_json_schema()
    required = ", ".join(js.get("required", []))
    return (
        f"Reply with one JSON object that validates against this JSON Schema for {schema.__name__} "
        f"(required fields: {required}). Use exactly these field names and types; do not add or rename fields.\n"
        + json.dumps(js, separators=(",", ":"))
    )


def build_providers(keys: dict[str, str | None], *,
                    modal_urls: dict[str, str] | None = None) -> dict[str, Provider]:
    """Instantiate a provider for every key that is present. Modal also needs its Model API URLs."""
    out: dict[str, Provider] = {}
    if keys.get("anthropic"):
        out["anthropic"] = AnthropicProvider(keys["anthropic"])
    if keys.get("modal") and modal_urls:
        out["modal"] = ModalModelProvider(keys["modal"], modal_urls)
    return out
