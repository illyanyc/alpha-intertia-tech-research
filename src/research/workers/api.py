"""Control-plane routes for execution targets.

Dashboard routes (the dashboard token): the default target, registration codes, the worker list,
revoke. Worker routes (a worker's own token): register, heartbeat, claim, and everything a leased
epoch needs, under ``/worker/leases/{lease_id}``. Every model call there is reserved against this
process's spend ledger, so the caps hold wherever an epoch runs; the worker holds no provider or
Turbopuffer key. A lease that expired or belongs to another worker gets 409 and the worker stops.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import asdict
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from research import models as domain
from research.chat.models import Conversation, Message
from research.citations.models import CitationReport
from research.discovery import DiscoverRequest, DiscoverResult, DiscoveryRefused
from research.epoch import EpochManifest, EpochRecord, git_revision
from research.lab.lean_batch import LeanJob
from research.models import Budget, ItemRecord, Lesson, SearchRequest, SearchResponse
from research.models_client import Completion, ModelClient
from research.queue import EpochManager
from research.runtime import Runtime
from research.spend import Reservation, SpendError
from research.store import CORPUS_NAMESPACES
from research.workers.models import (
    CLOUD,
    Claim,
    DiscoverCall,
    ExecutionView,
    Finish,
    HandoffEvent,
    Heartbeat,
    HoldRequest,
    ItemRef,
    JobView,
    Lease,
    MedianRequest,
    ModelCall,
    RecordUpload,
    RegisterRequest,
    RegisterResponse,
    RegistrationCode,
    RegistrationCodeRequest,
    Renewal,
    ReservationRef,
    TargetUpdate,
    WorkerEvent,
    WorkerView,
)
from research.workers.registry import CODE_TTL_S, RegistrationError, WorkerRegistry

# Handoff objects a worker may send for the citation agent: the domain models, by class name.
HANDOFF_TYPES: dict[str, type[BaseModel]] = {
    name: cls for name, cls in vars(domain).items()
    if inspect.isclass(cls) and issubclass(cls, BaseModel) and cls.__module__ == domain.__name__
}
MAX_EVENTS_PER_POST = 200


class FallbackUpdate(BaseModel):
    enabled: bool


class RecentManifests(BaseModel):
    phenomenon: str = Field(max_length=4000)
    limit: int = Field(default=3, ge=1, le=20)


class LessonQuery(BaseModel):
    corpus: str
    limit: int = Field(default=5, ge=1, le=50)


def spend_error(exc: SpendError) -> HTTPException:
    """402 with the exception class, so the worker re-raises the same SpendError subclass."""
    return HTTPException(402, {"spend_error": type(exc).__name__, "detail": str(exc)})


def _registry(request: Request) -> WorkerRegistry:
    reg = request.app.state.workers
    if reg is None:
        raise HTTPException(503, "epoch runtime is not configured")
    return reg


def _runtime(request: Request) -> Runtime:
    rt = request.app.state.runtime
    if rt is None:
        raise HTTPException(503, "epoch runtime is not configured")
    return rt


def _worker(request: Request, authorization: Annotated[str | None, Header()] = None) -> WorkerView:
    reg = _registry(request)
    if not authorization or not authorization.startswith("Bearer rw_"):
        raise HTTPException(401, "missing or invalid worker token")
    worker = reg.authenticate(authorization[7:])
    if worker is None:
        raise HTTPException(401, "worker token is invalid or revoked")
    return worker


RegistryDep = Annotated[WorkerRegistry, Depends(_registry)]
RuntimeDep = Annotated[Runtime, Depends(_runtime)]
WorkerDep = Annotated[WorkerView, Depends(_worker)]


def _lease(lease_id: str, worker: WorkerDep, reg: RegistryDep) -> JobView:
    job = reg.leased(lease_id, worker.id)
    if job is None:
        raise HTTPException(409, "lease expired or not yours; stop this epoch")
    return job


LeaseDep = Annotated[JobView, Depends(_lease)]


def _manager(request: Request) -> EpochManager:
    mgr = request.app.state.manager
    if mgr is None:
        raise HTTPException(503, "epoch runtime is not configured")
    return mgr


ManagerDep = Annotated[EpochManager, Depends(_manager)]


def execution_view(reg: WorkerRegistry) -> ExecutionView:
    workers = reg.workers()
    return ExecutionView(default_target=reg.default_target(), fallback_to_cloud=reg.fallback_to_cloud(),
                         targets=[CLOUD, *(w.name for w in workers if not w.revoked)], workers=workers,
                         jobs=reg.jobs(20))


def check_target(reg: WorkerRegistry | None, target: str | None) -> None:
    if target is None or target == CLOUD:
        return
    if reg is None or not reg.active(target):
        raise HTTPException(422, f"unknown execution target {target!r}: use 'cloud' or a registered worker")


def dashboard_router(auth: Sequence[Any]) -> APIRouter:
    router = APIRouter(dependencies=list(auth))

    @router.get("/execution")
    async def execution(reg: RegistryDep) -> ExecutionView:
        return execution_view(reg)

    @router.post("/execution/target")
    async def set_target(body: TargetUpdate, reg: RegistryDep) -> ExecutionView:
        try:
            reg.set_default_target(body.target)
        except RegistrationError as exc:
            raise HTTPException(422, str(exc)) from exc
        return execution_view(reg)

    @router.post("/execution/fallback")
    async def set_fallback(body: FallbackUpdate, reg: RegistryDep) -> ExecutionView:
        reg.set_fallback_to_cloud(body.enabled)
        return execution_view(reg)

    @router.post("/workers/registration-code")
    async def registration_code(body: RegistrationCodeRequest, reg: RegistryDep) -> RegistrationCode:
        """One-time, 15 minutes. Typed into scripts/setup-mac-worker.sh, which trades it for a token."""
        return RegistrationCode(code=reg.issue_code(body.name), expires_in_s=CODE_TTL_S, name=body.name)

    @router.post("/workers/{worker_id}/revoke")
    async def revoke(worker_id: str, reg: RegistryDep) -> WorkerView:
        worker = reg.revoke(worker_id) if worker_id.replace("_", "").isalnum() else None
        if worker is None:
            raise HTTPException(404, "active worker not found")
        return worker

    return router


def worker_router() -> APIRouter:  # noqa: C901 - one small handler per worker call
    router = APIRouter(prefix="/worker")
    lease_prefix = "/leases/{lease_id}"

    @router.post("/register")
    async def register(body: RegisterRequest, reg: RegistryDep) -> RegisterResponse:
        try:
            worker_id, token = reg.register(body.code, body.name)
        except RegistrationError as exc:
            raise HTTPException(401, str(exc)) from exc
        return RegisterResponse(worker_id=worker_id, name=body.name, token=token)

    @router.get("/me")
    async def me(worker: WorkerDep) -> WorkerView:
        return worker

    @router.post("/heartbeat")
    async def heartbeat(body: Heartbeat, worker: WorkerDep, reg: RegistryDep) -> dict[str, bool]:
        reg.heartbeat(worker.id, body)
        return {"ok": True}

    @router.post("/deregister")
    async def deregister(worker: WorkerDep, reg: RegistryDep) -> dict[str, bool]:
        """The worker revokes its own token (the setup script's --uninstall)."""
        reg.revoke(worker.id)
        return {"revoked": True}

    @router.post("/claim")
    async def claim(worker: WorkerDep, reg: RegistryDep, rt: RuntimeDep) -> Claim:
        got = reg.claim(worker)
        if got is None:
            return Claim()
        job, lease_id = got
        return Claim(lease=Lease(
            lease_id=lease_id, lease_s=reg.lease_s, spec=job.spec,
            routing=rt.models.routing.model_dump(mode="json"), prices=rt.ledger.prices.model_dump(mode="json"),
            namespaces={c: rt.store.namespace_name(c) for c in CORPUS_NAMESPACES},
            git_rev=git_revision(rt.settings.repo_dir), citations=rt.citations is not None,
            lean_batch=rt.runner.lean_queue is not None,
        ))

    @router.post(lease_prefix + "/renew")
    async def renew(lease_id: str, worker: WorkerDep, reg: RegistryDep) -> Renewal:
        job = reg.renew(lease_id, worker.id)
        if job is None:
            raise HTTPException(409, "lease expired or not yours; stop this epoch")
        return Renewal(cancel=job.cancel_requested)

    @router.post(lease_prefix + "/events")
    async def events(body: list[WorkerEvent], job: LeaseDep, worker: WorkerDep, mgr: ManagerDep) -> dict[str, int]:
        for e in body[:MAX_EVENTS_PER_POST]:
            await mgr.observe(job.id, e.kind, {**e.payload, "worker": worker.name})
        return {"accepted": min(len(body), MAX_EVENTS_PER_POST)}

    @router.post(lease_prefix + "/finish")
    async def finish(lease_id: str, body: Finish, worker: WorkerDep, reg: RegistryDep) -> JobView:
        job = reg.finish(lease_id, worker.id, ok=body.ok, error=body.error)
        if job is None:
            raise HTTPException(409, "lease expired or not yours")
        return job

    # ---- models and the spend ledger: all reserved here

    def worker_models(request: Request, rt: Runtime) -> ModelClient:
        """A trace-free client on the same ledger and providers (the API's own epoch traces stay its own)."""
        client = getattr(request.app.state, "worker_models", None)
        if client is None or client.ledger is not rt.ledger:
            client = request.app.state.worker_models = ModelClient(rt.ledger, rt.models.routing, rt.models.providers)
        return client

    @router.post(lease_prefix + "/model")
    async def model(body: ModelCall, job: LeaseDep, request: Request, rt: RuntimeDep) -> Completion:
        if body.role not in rt.models.routing.agents:
            raise HTTPException(422, f"unknown agent role {body.role!r}")
        try:
            return await worker_models(request, rt).complete(
                job.id, body.role, body.system, body.user, attempt=body.attempt, model=body.model,
                epoch_cap=body.epoch_cap, min_tokens=body.min_tokens)
        except SpendError as exc:
            raise spend_error(exc) from exc
        except ValueError as exc:  # a model the role may not use
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - the provider failed; the worker records the error
            raise HTTPException(502, f"{type(exc).__name__}: {exc}"[:2000]) from exc

    @router.post(lease_prefix + "/ledger/start")
    async def ledger_start(job: LeaseDep, rt: RuntimeDep) -> dict[str, bool]:
        try:
            await rt.ledger.start_epoch(job.id)
        except SpendError as exc:
            raise spend_error(exc) from exc
        return {"ok": True}

    @router.post(lease_prefix + "/ledger/budget")
    async def ledger_budget(job: LeaseDep, rt: RuntimeDep) -> Budget:
        return await rt.ledger.budget(job.id)

    @router.post(lease_prefix + "/ledger/totals")
    async def ledger_totals(job: LeaseDep, rt: RuntimeDep) -> dict[str, float]:
        return await rt.ledger.totals()

    @router.post(lease_prefix + "/ledger/median")
    async def ledger_median(body: MedianRequest, job: LeaseDep, rt: RuntimeDep) -> dict[str, int | None]:
        return {"tokens": await rt.ledger.median_output(body.role, body.model, min_epochs=body.min_epochs)}

    @router.post(lease_prefix + "/ledger/hold")
    async def ledger_hold(body: HoldRequest, job: LeaseDep, rt: RuntimeDep) -> dict[str, Any]:
        try:
            return asdict(await rt.ledger.hold(job.id, body.label, body.usd, epoch_cap=body.epoch_cap))
        except SpendError as exc:
            raise spend_error(exc) from exc

    @router.post(lease_prefix + "/ledger/release")
    async def ledger_release(body: ReservationRef, job: LeaseDep, rt: RuntimeDep) -> dict[str, bool]:
        cur = await rt.ledger.db.execute("SELECT epoch_id FROM ledger WHERE id = ?", (body.id,))
        row = await cur.fetchone()
        if row is None or row[0] != job.id:
            raise HTTPException(404, "no such reservation on this epoch")
        await rt.ledger.release(Reservation(id=body.id, epoch_id=job.id, model="", usd=0.0))
        return {"ok": True}

    # ---- the store, memory, discovery

    @router.post(lease_prefix + "/store/search")
    async def store_search(body: SearchRequest, job: LeaseDep, rt: RuntimeDep) -> SearchResponse:
        return await rt.store.search(body)

    @router.post(lease_prefix + "/store/get")
    async def store_get(body: ItemRef, job: LeaseDep, rt: RuntimeDep) -> ItemRecord | None:
        if body.corpus not in CORPUS_NAMESPACES:
            raise HTTPException(422, "unknown corpus")
        return await rt.store.get(body.corpus, body.id)  # type: ignore[arg-type]

    @router.post(lease_prefix + "/memory/recent")
    async def memory_recent(body: LessonQuery, job: LeaseDep, rt: RuntimeDep) -> list[Lesson]:
        if rt.runner.memory is None or body.corpus not in CORPUS_NAMESPACES:
            return []
        return await rt.runner.memory.recent_lessons(body.corpus, body.limit)  # type: ignore[arg-type]

    @router.post(lease_prefix + "/memory/write")
    async def memory_write(body: Lesson, job: LeaseDep, rt: RuntimeDep) -> dict[str, str | None]:
        if body.epoch_id != job.id:
            raise HTTPException(422, "a lesson belongs to the leased epoch")
        return {"id": await rt.runner.memory.write_lesson(body) if rt.runner.memory else None}

    @router.post(lease_prefix + "/discover", response_model=None)
    async def discover(body: DiscoverCall, job: LeaseDep, rt: RuntimeDep) -> DiscoverResult | JSONResponse:
        if rt.runner.discovery is None:
            return JSONResponse({"refused": "discovery is not configured on the control plane"}, status_code=409)
        try:
            req = DiscoverRequest.model_validate(body.arguments)
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
        try:
            return await rt.runner.discovery.discover(req, requested_by=body.requested_by, epoch_id=job.id)
        except DiscoveryRefused as exc:
            return JSONResponse({"refused": str(exc)}, status_code=409)

    # ---- handoffs, citations, the Lean batch queue

    @router.post(lease_prefix + "/conversations")
    async def save_conversation(body: Conversation, job: LeaseDep, rt: RuntimeDep) -> Conversation:
        if body.epoch_id != job.id or not body.id.startswith(f"h-{job.id}-"):
            raise HTTPException(422, "a handoff conversation belongs to the leased epoch")
        return await rt.conversations.save_conversation(body)

    @router.post(lease_prefix + "/messages")
    async def post_message(body: Message, job: LeaseDep, rt: RuntimeDep) -> Message:
        if not body.conversation_id.startswith(f"h-{job.id}-"):
            raise HTTPException(422, "a handoff message belongs to the leased epoch")
        return await rt.conversations.post(body)

    @router.post(lease_prefix + "/citations/handoff")
    async def citations_handoff(body: HandoffEvent, job: LeaseDep, rt: RuntimeDep) -> dict[str, bool]:
        if rt.citations is None:
            return {"ok": False}
        if body.obj.type == "str":
            obj: Any = str(body.obj.data)
        elif (cls := HANDOFF_TYPES.get(body.obj.type)) is not None:
            obj = cls.model_validate(body.obj.data)
        else:
            raise HTTPException(422, f"unknown handoff type {body.obj.type!r}")
        await rt.citations.on_handoff(job.id, body.sender, body.recipient, obj)
        return {"ok": True}

    @router.post(lease_prefix + "/citations/check")
    async def citations_check(body: dict[str, Any], job: LeaseDep, rt: RuntimeDep) -> CitationReport:
        if rt.citations is None:
            raise HTTPException(503, "the citation agent is not configured")
        record = EpochRecord.model_validate(body)
        if record.epoch_id != job.id:
            raise HTTPException(422, "the record belongs to another epoch")
        return await rt.citations.check_epoch(record)

    @router.post(lease_prefix + "/lean-batch")
    async def lean_batch(body: list[LeanJob], job: LeaseDep, rt: RuntimeDep) -> list[LeanJob]:
        if rt.runner.lean_queue is None:
            return []
        if any(j.epoch_id != job.id for j in body):
            raise HTTPException(422, "Lean jobs belong to the leased epoch")
        return rt.runner.lean_queue.add(body)

    # ---- records

    @router.post(lease_prefix + "/manifests")
    async def manifests(body: RecentManifests, job: LeaseDep, rt: RuntimeDep) -> list[EpochManifest]:
        return await rt.sink.recent_manifests(body.phenomenon, body.limit)

    @router.post(lease_prefix + "/record")
    async def upload_record(body: RecordUpload, job: LeaseDep, rt: RuntimeDep) -> dict[str, str]:
        record = EpochRecord.model_validate(body.record)
        manifest = EpochManifest.model_validate(body.manifest)
        if record.epoch_id != job.id or manifest.epoch_id != job.id:
            raise HTTPException(422, "the record belongs to another epoch")
        record = record.model_copy(update={"spec": record.spec.model_copy(update={"target": job.target})})
        key = await rt.sink.save(record, manifest, body.trace)
        if body.notebook:
            notebooks = rt.settings.state_dir / "notebooks"
            notebooks.mkdir(parents=True, exist_ok=True)
            (notebooks / f"{job.id}.ipynb").write_text(body.notebook)
        return {"trace_key": key}

    return router
