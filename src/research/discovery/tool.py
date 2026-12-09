"""Discovery as an agent tool: a name, a JSON schema, and one call that never raises on a refusal.

A tool registry registers ``tool_spec()`` and dispatches to ``run_tool``. In-process agents can also
call ``AgentDeps.discover`` directly.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from research.discovery.models import DiscoverRequest
from research.discovery.service import DiscoveryRefused, DiscoveryService

TOOL_NAME = "discover_literature"
TOOL_DESCRIPTION = (
    "Find new papers on free sources (arXiv, OpenAlex, Semantic Scholar, CORE; open PDFs via Unpaywall) and add "
    "the ones that pass this corpus's admission rule to the store, so every agent can search them. Returns what "
    "was added and why the rest was skipped. Rate limited and capped per epoch and per day. It does not search "
    "the store: use search for that, and call this only when the store has a gap."
)


def tool_spec() -> dict[str, Any]:
    return {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": DiscoverRequest.model_json_schema()}


async def run_tool(
    service: DiscoveryService, arguments: dict[str, Any], *, agent: str, epoch_id: str | None = None
) -> dict[str, Any]:
    try:
        req = DiscoverRequest.model_validate(arguments)
    except ValidationError as exc:
        return {"error": "invalid arguments", "detail": exc.errors(include_url=False, include_context=False)}
    try:
        result = await service.discover(req, requested_by=f"agent:{agent}", epoch_id=epoch_id)
    except DiscoveryRefused as exc:
        return {"refused": str(exc)}
    return result.model_dump(mode="json")
