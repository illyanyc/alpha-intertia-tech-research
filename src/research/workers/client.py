"""The worker's side of the control plane: one HTTP client and the remote stand-ins the epoch runner
uses in place of the store, the spend ledger, the model client, memory, discovery, conversations, the
citation agent, the Lean batch queue, and the record sink.

Every call is scoped to the worker's lease. A 402 re-raises the control plane's ``SpendError``
subclass, so a cap reached on the API ends the epoch with outcome ``budget`` exactly as it would on
cloud. A 409 means the lease is gone (expired, revoked, or reassigned): ``LeaseLost``.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any

import httpx
from pydantic import BaseModel

from research import spend
from research.chat.models import Conversation, Message
from research.citations.models import CitationReport
from research.discovery import DiscoverRequest, DiscoverResult, DiscoveryRefused
from research.epoch import EpochManifest, EpochRecord
from research.lab.lean_batch import LeanJob
from research.models import Budget, Corpus, ItemRecord, Lesson, SearchRequest, SearchResponse
from research.models_client import Completion, ModelClient, Routing
from research.spend import PriceTable, Reservation, SpendError
from research.workers.models import (
    Claim,
    Finish,
    HandoffEvent,
    Heartbeat,
    ModelCall,
    RecordUpload,
    RegisterResponse,
    Renewal,
    TypedObject,
    WorkerEvent,
    WorkerView,
)

log = logging.getLogger("research.workers.client")
CONNECT_RETRIES = 4


class LeaseLost(RuntimeError):  # noqa: N818 - matches the control plane's 409
    pass


class ControlPlaneError(RuntimeError):
    pass


def _spend_error(detail: Any) -> SpendError:
    name = detail.get("spend_error") if isinstance(detail, dict) else None
    cls = getattr(spend, name, None) if isinstance(name, str) else None
    message = detail.get("detail", "") if isinstance(detail, dict) else str(detail)
    if isinstance(cls, type) and issubclass(cls, SpendError):
        return cls(message)
    return SpendError(message)


class ControlPlane:
    """``transport`` is for tests (``httpx.ASGITransport`` over the API app); production uses the network."""

    def __init__(self, url: str, token: str | None = None, *, transport: httpx.AsyncBaseTransport | None = None,
                 timeout_s: float = 900.0) -> None:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = httpx.AsyncClient(base_url=url.rstrip("/"), headers=headers, transport=transport,
                                       timeout=httpx.Timeout(timeout_s, connect=15.0))

    async def close(self) -> None:
        await self._http.aclose()

    async def request(self, method: str, path: str, body: Any = None) -> Any:
        if isinstance(body, BaseModel):
            body = body.model_dump(mode="json")
        elif isinstance(body, list):
            body = [b.model_dump(mode="json") if isinstance(b, BaseModel) else b for b in body]
        for attempt in range(CONNECT_RETRIES + 1):
            try:
                resp = await self._http.request(method, path, json=body)
                break
            except httpx.ConnectError:  # the request was never sent, so a retry cannot double-charge
                if attempt == CONNECT_RETRIES:
                    raise
                await asyncio.sleep(2 ** attempt)
        if resp.status_code < 400:
            return resp.json()
        try:
            payload = resp.json()
            detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
        except ValueError:
            detail = resp.text[:500]
        if resp.status_code == 402:
            raise _spend_error(detail)
        if resp.status_code == 409 and "/leases/" in path:
            if isinstance(detail, dict) and "refused" in detail:
                raise DiscoveryRefused(detail["refused"])
            raise LeaseLost(str(detail))
        raise ControlPlaneError(f"{method} {path}: {resp.status_code} {detail}")

    async def post(self, path: str, body: Any = None) -> Any:
        return await self.request("POST", path, body if body is not None else {})

    # ---- worker lifecycle

    async def register(self, code: str, name: str, platform: str) -> RegisterResponse:
        return RegisterResponse.model_validate(
            await self.post("/worker/register", {"code": code, "name": name, "platform": platform}))

    async def me(self) -> WorkerView:
        return WorkerView.model_validate(await self.request("GET", "/worker/me"))

    async def healthz(self) -> dict[str, Any]:
        return await self.request("GET", "/healthz")

    async def heartbeat(self, beat: Heartbeat) -> None:
        await self.post("/worker/heartbeat", beat)

    async def deregister(self) -> None:
        await self.post("/worker/deregister")

    async def claim(self) -> Claim:
        return Claim.model_validate(await self.post("/worker/claim"))

    def lease(self, lease_id: str) -> LeaseClient:
        return LeaseClient(self, lease_id)


class LeaseClient:
    def __init__(self, cp: ControlPlane, lease_id: str) -> None:
        self.cp = cp
        self.lease_id = lease_id

    async def post(self, op: str, body: Any = None) -> Any:
        return await self.cp.post(f"/worker/leases/{self.lease_id}/{op}", body)

    async def renew(self) -> Renewal:
        return Renewal.model_validate(await self.post("renew"))

    async def events(self, events: list[WorkerEvent]) -> None:
        await self.post("events", events)

    async def finish(self, ok: bool, error: str | None = None) -> None:
        await self.post("finish", Finish(ok=ok, error=error[:4000] if error else None))


class RemoteLedger:
    """The control plane's ``SpendLedger``, seen through the lease. Prices come from the control plane."""

    def __init__(self, lease: LeaseClient, prices: PriceTable) -> None:
        self.lease = lease
        self.prices = prices

    async def start_epoch(self, epoch_id: str) -> None:
        await self.lease.post("ledger/start")

    async def budget(self, epoch_id: str) -> Budget:
        return Budget.model_validate(await self.lease.post("ledger/budget"))

    async def totals(self) -> dict[str, float]:
        return await self.lease.post("ledger/totals")

    async def median_output(self, role: str, model: str, *, min_epochs: int = 10) -> int | None:
        body = {"role": role, "model": model, "min_epochs": min_epochs}
        return (await self.lease.post("ledger/median", body))["tokens"]

    async def hold(self, epoch_id: str, label: str, usd: float, *, epoch_cap: float | None = None) -> Reservation:
        return Reservation(**await self.lease.post("ledger/hold", {"label": label, "usd": usd, "epoch_cap": epoch_cap}))

    async def release(self, res: Reservation) -> None:
        await self.lease.post("ledger/release", {"id": res.id})

    async def reserve(self, *args: Any, **kwargs: Any) -> Reservation:
        raise SpendError("reservations are made by the control plane with each model call")


class RemoteModelClient(ModelClient):
    """Routing is local (the control plane's copy); every completion is reserved, called, and settled
    on the control plane, which holds the provider keys."""

    def __init__(self, lease: LeaseClient, ledger: RemoteLedger, routing: Routing) -> None:
        super().__init__(ledger, routing, {})  # type: ignore[arg-type]
        self.lease = lease

    async def complete(self, epoch_id: str, role: str, system: str, user: str, *, attempt: int = 1,
                       model: str | None = None, epoch_cap: float | None = None,
                       min_tokens: int | None = None) -> Completion:
        completion = Completion.model_validate(await self.lease.post("model", ModelCall(
            role=role, system=system, user=user, attempt=attempt, model=model, epoch_cap=epoch_cap,
            min_tokens=min_tokens)))
        if self._trace is not None:
            await self._trace(completion)
        return completion


class RemoteStore:
    def __init__(self, lease: LeaseClient, namespaces: dict[str, str]) -> None:
        self.lease = lease
        self.namespaces = namespaces

    def namespace_name(self, corpus: str) -> str:
        return self.namespaces[corpus]

    async def search(self, req: SearchRequest, *, lexical_only: bool = False) -> SearchResponse:
        return SearchResponse.model_validate(await self.lease.post("store/search", req))

    async def get(self, corpus: Corpus, item_id: str) -> ItemRecord | None:
        data = await self.lease.post("store/get", {"corpus": corpus, "id": item_id})
        return ItemRecord.model_validate(data) if data else None


class RemoteMemory:
    def __init__(self, lease: LeaseClient) -> None:
        self.lease = lease

    async def recent_lessons(self, corpus: Corpus, limit: int = 5, now: datetime | None = None) -> list[Lesson]:
        return [Lesson.model_validate(x) for x in await self.lease.post("memory/recent",
                                                                       {"corpus": corpus, "limit": limit})]

    async def write_lesson(self, lesson: Lesson) -> str:
        return (await self.lease.post("memory/write", lesson))["id"] or ""


class RemoteDiscovery:
    def __init__(self, lease: LeaseClient) -> None:
        self.lease = lease

    async def discover(self, req: DiscoverRequest, *, requested_by: str, epoch_id: str | None = None) -> DiscoverResult:
        return DiscoverResult.model_validate(await self.lease.post("discover", {
            "arguments": req.model_dump(mode="json"), "requested_by": requested_by}))


class RemoteConversations:
    def __init__(self, lease: LeaseClient) -> None:
        self.lease = lease

    async def save_conversation(self, c: Conversation) -> Conversation:
        return Conversation.model_validate(await self.lease.post("conversations", c))

    async def post(self, m: Message) -> Message:
        return Message.model_validate(await self.lease.post("messages", m))


def typed(obj: BaseModel | str) -> TypedObject:
    if isinstance(obj, str):
        return TypedObject(type="str", data=obj)
    return TypedObject(type=type(obj).__name__, data=obj.model_dump(mode="json"))


class RemoteCitations:
    def __init__(self, lease: LeaseClient) -> None:
        self.lease = lease

    async def on_handoff(self, epoch_id: str, sender: str, recipient: str, obj: BaseModel | str) -> None:
        """Like the agent's own: never raises."""
        try:
            await self.lease.post("citations/handoff", HandoffEvent(sender=sender, recipient=recipient, obj=typed(obj)))
        except LeaseLost:
            raise
        except Exception:  # noqa: BLE001 - a handoff the agent misses is re-read from the record at check time
            log.warning("handoff %s -> %s not sent to the citation agent", sender, recipient, exc_info=True)

    async def check_epoch(self, record: EpochRecord) -> CitationReport:
        return CitationReport.model_validate(await self.lease.post("citations/check", record.model_dump(mode="json")))


class RemoteLeanQueue:
    """``LeanBatchQueue.add`` is synchronous, so jobs are buffered and sent by ``flush``."""

    def __init__(self, lease: LeaseClient) -> None:
        self.lease = lease
        self.buffer: list[LeanJob] = []

    def add(self, jobs: list[LeanJob]) -> list[LeanJob]:
        known = {j.statement for j in self.buffer}
        new = [j for j in jobs if j.statement not in known and not known.add(j.statement)]
        self.buffer.extend(new)
        return new

    async def flush(self) -> None:
        if self.buffer:
            await self.lease.post("lean-batch", self.buffer)
            self.buffer = []


class RemoteRecordSink:
    """Records, manifests, traces, and the epoch's notebook go to the control plane's record store."""

    def __init__(self, lease: LeaseClient, notebooks_dir: Any = None) -> None:
        self.lease = lease
        self.notebooks_dir = notebooks_dir

    def trace_key(self, epoch_id: str) -> str:
        return f"traces/{epoch_id}.json"

    async def save(self, record: EpochRecord, manifest: EpochManifest, trace: dict) -> str:
        notebook = None
        if self.notebooks_dir is not None and (path := self.notebooks_dir / f"{record.epoch_id}.ipynb").exists():
            notebook = path.read_text()
        out = await self.lease.post("record", RecordUpload(
            record=record.model_dump(mode="json"), manifest=manifest.model_dump(mode="json"),
            trace=trace, notebook=notebook))
        return out["trace_key"]

    async def recent_manifests(self, phenomenon: str, limit: int = 3) -> list[EpochManifest]:
        return [EpochManifest.model_validate(m)
                for m in await self.lease.post("manifests", {"phenomenon": phenomenon, "limit": limit})]
