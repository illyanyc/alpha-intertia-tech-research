"""Provider billing errors: detect them, pause normal epochs, probe, resume.

A provider that refuses calls for billing reasons (Anthropic's "credit balance is too low", a spend or
usage limit, an exhausted quota, HTTP 402) fails every epoch that touches it. The model client trips the
monitor on the first such error; the queue then holds normal epochs instead of burning them, the
scheduler probes with a one-token request every ``billing_probe_minutes`` and, while the block lasts,
runs exploratory epochs on the open models only (``[degraded]`` in config/models.toml). A successful
probe clears the block and releases the held epochs.

State lives in ``state/provider-billing.json`` so a restart keeps the block (and the banner).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from research.models_client import Provider, Routing
from research.provider_errors import billing_error
from research.spend import SpendLedger, estimate_tokens

PROBE_EPOCH = "billing-probe"
PROBE_SYSTEM = "Reply with the single word ok."
PROBE_USER = "ok"


class Block(BaseModel):
    provider: str
    error: str
    since: datetime
    last_probe_at: datetime | None = None
    probes: int = 0
    last_probe_error: str | None = None


class BillingState(BaseModel):
    blocked: dict[str, Block] = Field(default_factory=dict)
    last_cleared: Block | None = None
    cleared_at: datetime | None = None


class BillingMonitor:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.state = BillingState.model_validate_json(path.read_text()) if path.exists() else BillingState()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(self.state.model_dump_json(indent=1))
        tmp.replace(self.path)

    @property
    def blocked(self) -> dict[str, Block]:
        return self.state.blocked

    def is_blocked(self, provider: str | None = None) -> bool:
        return bool(self.state.blocked) if provider is None else provider in self.state.blocked

    def trip(self, provider: str, error: str, now: datetime | None = None) -> None:
        """Record a billing refusal. The first one starts the block; later ones keep its start time."""
        if provider in self.state.blocked:
            self.state.blocked[provider].error = error[:500]
        else:
            self.state.blocked[provider] = Block(provider=provider, error=error[:500], since=now or datetime.now(UTC))
        self._save()

    def clear(self, provider: str, now: datetime | None = None) -> None:
        block = self.state.blocked.pop(provider, None)
        if block is not None:
            self.state.last_cleared, self.state.cleared_at = block, now or datetime.now(UTC)
            self._save()

    def status(self) -> dict[str, Any]:
        return json.loads(self.state.model_dump_json())


def probe_model(routing: Routing, ledger: SpendLedger, provider: str) -> str | None:
    """The cheapest routed model on ``provider`` (by output price), for the one-token probe."""
    models = [m for m in routing.models() if m in ledger.prices.models and ledger.prices.models[m].provider == provider]
    return min(models, key=lambda m: (ledger.prices.models[m].output, m)) if models else None


async def probe(monitor: BillingMonitor, providers: dict[str, Provider], routing: Routing, ledger: SpendLedger,
                now: datetime | None = None) -> dict[str, str]:
    """One tiny request per blocked provider, charged to the ledger. Clears each provider that answers;
    returns provider -> "ok" or the error."""
    now = now or datetime.now(UTC)
    out: dict[str, str] = {}
    for name, block in list(monitor.blocked.items()):
        model = probe_model(routing, ledger, name)
        provider = providers.get(name)
        block.last_probe_at, block.probes = now, block.probes + 1
        if model is None or provider is None:
            block.last_probe_error = out[name] = "no configured model on this provider to probe with"
            continue
        tokens = estimate_tokens(PROBE_SYSTEM) + estimate_tokens(PROBE_USER)
        try:
            res = await ledger.reserve(PROBE_EPOCH, model, tokens, 16, expected_output_tokens=16, role="billing_probe")
        except Exception as exc:  # noqa: BLE001 - a spend cap blocks the probe; it is retried next time
            block.last_probe_error = out[name] = f"probe not sent: {type(exc).__name__}: {exc}"[:500]
            continue
        try:
            reply = await provider.complete(model=model, system=PROBE_SYSTEM, user=PROBE_USER,
                                            max_tokens=res.max_tokens)
        except Exception as exc:  # noqa: BLE001 - any failure keeps the block; only a billing error updates it
            await ledger.settle(res, tokens, 0)
            block.last_probe_error = out[name] = f"{type(exc).__name__}: {exc}"[:500]
            if (message := billing_error(exc)) is not None:
                block.error = message
            continue
        await ledger.settle(res, reply.input_tokens, reply.output_tokens, stop_reason=reply.stop_reason)
        out[name] = "ok"
        monitor.clear(name, now)
    monitor._save()
    return out


def degraded_routing(routing: Routing, ledger: SpendLedger, blocked: set[str]) -> Routing:
    """The routing for exploratory epochs: each tier in ``[degraded]`` moves to its open model, fallbacks
    and the escalation stay off any blocked provider. Raises if a tier would still use a blocked provider."""
    def provider(model: str) -> str:
        return ledger.prices.models[model].provider

    data = routing.model_dump()
    for name, tier in data["tiers"].items():
        tier["model"] = routing.degraded.get(name, tier["model"])
        if tier.get("fallback") and provider(tier["fallback"]) in blocked:
            tier["fallback"] = None
        if provider(tier["model"]) in blocked:
            raise ValueError(f"tier {name!r} has no [degraded] model off {provider(tier['model'])!r}")
    for route in data["agents"].values():
        if route.get("tier"):
            route["model"] = ""
    return Routing.model_validate(data)
