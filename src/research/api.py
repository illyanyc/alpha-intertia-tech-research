"""FastAPI control API. External callers use HTTP; agents call the same Store in-process."""

import asyncio
import json
import logging
import os
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field, SecretStr

from research import redact
from research.breaker import topic_pauses
from research.bulk.backfill import backfill_registry
from research.bulk.jobs import JobStore, core_progress, default_cap_period
from research.bulk.library_client import BulkLibraryClient
from research.bulk.rawstore import raw_store_from_settings
from research.chat.api import chat_router
from research.citations import bibliography
from research.citations.agent import CitationAgent
from research.citations.models import CitationReport, FlaggedClaim
from research.config import Settings
from research.discovery import DiscoverRequest, DiscoverResult, DiscoveryRefused
from research.epoch import EpochRecord, EpochSpec, git_revision
from research.epoch_configs import ConfigPreset, live_presets, load_all, topics
from research.graph import open_graph_service
from research.graph.api import graph_router
from research.graph.nightly import GraphJobs, GraphUnit
from research.graph.store import GraphPaths
from research.library import LibraryClient, StoreLibraryClient, library_router
from research.login import CODE_TTL_S, SESSION_TTL_S, LoginBroker
from research.models import AddItemsRequest, AddItemsResponse, Corpus, ItemRecord, SearchRequest, SearchResponse
from research.models_client import ModelClient, Routing
from research.pace import compute_pace, typical_epoch_usd
from research.queue import EpochManager, QueueState
from research.refdata import pack_for
from research.runtime import Runtime, build_runtime
from research.selfdev.control import AutonomyStore, Checkpoint, Control
from research.selfdev.scheduler import AutonomyConfig
from research.spend import CONFIG_DIR, Caps, PriceTable, SpendError, SpendLedger, TruncationRow
from research.store import CORPUS_NAMESPACES, HIDDEN_CORPORA, Store
from research.workers.api import check_target, dashboard_router, worker_router
from research.workers.dispatch import RemoteDispatcher
from research.workers.registry import WorkerRegistry

log = logging.getLogger("research.api")
DASHBOARD = Path(__file__).resolve().parents[2] / "dashboard" / "index.html"
CHAT_DASHBOARD = DASHBOARD.with_name("chat.html")
LIBRARY_DASHBOARD = DASHBOARD.with_name("library.html")
GRAPH_DASHBOARD = DASHBOARD.with_name("graph.html")
UI_ASSETS = {"ui.css": "text/css; charset=utf-8", "shell.js": "text/javascript; charset=utf-8"}
GITHUB_REPO = os.environ.get("RESEARCH_GITHUB_REPO", "illyanyc/alpha-intertia-tech-research")
CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)
# Raw previews are fetched with the bearer token and shown from blob: URLs (PDF, images) or a sandboxed srcdoc
# frame (HTML snapshots); the PDF viewer runs as a plugin inside the blob document, hence object-src blob:.
LIBRARY_CSP = CSP.replace("img-src 'self' data:", "img-src 'self' data: blob:") + (
    "; frame-src 'self' blob:; object-src 'self' blob:"
)


class WarmRequest(BaseModel):
    corpora: list[Corpus] | None = None


class WarmResponse(BaseModel):
    namespaces: list[str]


class LoginCode(BaseModel):
    code: str
    expires_in_s: float


class LoginExchange(BaseModel):
    code: str = Field(min_length=20, max_length=200)


class LoginSession(BaseModel):
    token: str
    expires_in_s: float


class ReviewCompleteRequest(BaseModel):
    epoch_id: str = Field(min_length=1, max_length=100)
    system: str = Field(max_length=200_000)
    user: str = Field(max_length=400_000)
    role: Literal["review", "faculty_reader"] = "review"


class ReviewCompleteResponse(BaseModel):
    text: str


class AutonomyAction(BaseModel):
    reason: str = Field(default="", max_length=500)


class ResolveCheckpoint(BaseModel):
    note: str = Field(default="", max_length=1000)


class AutonomyView(BaseModel):
    control: Control
    scheduler: dict[str, Any]
    checkpoints: list[Checkpoint]
    digest_days: list[str]


class CapsUpdate(BaseModel):
    epoch_usd: float | None = Field(default=None, ge=0)
    day_usd: float | None = Field(default=None, ge=0)
    month_usd: float | None = Field(default=None, ge=0)
    epochs_per_day: int | None = Field(default=None, ge=0)


class EpochSummary(BaseModel):
    epoch_id: str
    corpus: str
    phenomenon: str
    outcome: str | None
    prompt_version: int
    git_rev: str
    started_at: str
    finished_at: str | None
    cost_usd: float
    failed_checks: int
    degraded: bool = False


def summarize(r: EpochRecord) -> EpochSummary:
    return EpochSummary(
        epoch_id=r.epoch_id, corpus=r.spec.corpus, phenomenon=r.spec.phenomenon, outcome=r.outcome,
        prompt_version=r.prompt_version, git_rev=r.git_rev, started_at=r.started_at.isoformat(),
        finished_at=r.finished_at.isoformat() if r.finished_at else None,
        cost_usd=round(sum(u.cost_usd for u in r.usage), 6), failed_checks=sum(1 for c in r.checks if not c.passed),
        degraded=r.spec.degraded,
    )


async def epoch_pace(rt: Runtime, spend: dict[str, float], corpus: str | None = None,
                     share: float = 1.0) -> dict[str, Any]:
    """Today's spend pace (research.pace) from the live caps, the ledger, and recent epochs' costs. For one topic,
    the caps are its share of the schedule's slots and the spend and typical epoch are its own."""
    records = [r for r in await rt.sink.list_records(30) if corpus is None or r.spec.corpus == corpus][:10]
    typical = typical_epoch_usd([sum(u.cost_usd for u in r.usage) for r in records if r.finished_at],
                                rt.ledger.caps.epoch_usd)
    caps = rt.ledger.caps
    return compute_pace(datetime.now(UTC), month_cap=caps.month_usd * share, day_cap=caps.day_usd * share,
                        month_spent=spend["month_usd"], today_spent=spend["day_usd"], typical=typical,
                        epoch_cap=caps.epoch_usd).model_dump(mode="json")


def topic_share(corpus: str) -> float:
    """The fraction of the scheduler's rotation slots that run this topic (every config when the rotation is empty)."""
    configs = {c.name: c.corpus for c in load_all()}
    try:
        rotation = AutonomyConfig.load().rotation
    except (OSError, ValueError):
        rotation = []
    slots = [configs.get(n) for n in rotation] or list(configs.values())
    return slots.count(corpus) / len(slots) if slots else 1.0


async def epoch_topics(rt: Runtime, q: QueueState) -> dict[str, str]:
    """Epoch id -> research topic (corpus). This month's untagged epochs are tagged in the ledger from their record
    (or the running spec), once, so filtering spend by topic stays a join."""
    for epoch_id in await rt.ledger.untagged_epochs():
        corpus = q.running_corpus if epoch_id == q.running else None
        if corpus is None and epoch_id.replace("-", "").isalnum():
            record = await rt.sink.load(epoch_id)
            corpus = record.spec.corpus if record else None
        if corpus:
            await rt.ledger.tag_epoch(epoch_id, corpus)
    out = await rt.ledger.epoch_corpora()
    if q.running and q.running_corpus:
        out[q.running] = q.running_corpus
    for spec in [*q.queued, *q.held]:
        if spec.epoch_id:
            out[spec.epoch_id] = spec.corpus
    return out


def checkpoint_epoch(cp: Checkpoint) -> str | None:
    """The epoch a checkpoint is about, when its ref names one (``<epoch id>`` or ``<epoch id>:<kind>``)."""
    head = cp.ref.split(":", 1)[0]
    return head if len(head) >= 16 and head[:8].isdigit() and "T" in head else None


def pack_ingests(rt: Runtime) -> dict[str, str]:
    """Corpus -> latest ingested_at among its reference pack's sources (an event the scheduler reacts to)."""
    registry = getattr(rt.store, "registry", None)
    out: dict[str, str] = {}
    if registry is None:
        return out
    for corpus in CORPUS_NAMESPACES:
        pack = pack_for(corpus)
        if pack is None:
            continue
        docs = [registry.get(corpus, src.key) for src in pack.sources()]
        times = [doc.ingested_at for doc in docs if doc is not None and doc.ingested_at]
        if times:
            out[corpus] = max(times)
    return out


def billing_hold(rt: Runtime, spec: EpochSpec) -> str | None:
    """Normal epochs wait while a provider is blocked for billing; degraded (open-model) epochs run."""
    if spec.degraded or rt.billing is None or not rt.billing.is_blocked():
        return None
    return "provider billing: " + ", ".join(sorted(rt.billing.blocked))


def truncation_summary(rows: list[TruncationRow]) -> dict[str, int]:
    """Today's output-limit hits: how many, how many an escalated retry recovered, how many were left cut."""
    hits = [r for r in rows if r.truncated in ("length", "reasoning_only")]
    recovered = [r for r in rows if r.escalated and r.truncated is None]
    return {"hits": len(hits), "recovered": len(recovered),
            "unrecovered": max(0, len(hits) - len(recovered))}


def _check_bearer(token: SecretStr | None, authorization: str | None, name: str) -> None:
    if token is None:
        raise HTTPException(503, f"{name} is not configured")
    expected = f"Bearer {token.get_secret_value()}"
    if not authorization or not secrets.compare_digest(authorization.encode(), expected.encode()):
        raise HTTPException(401, "missing or invalid bearer token")


def graph_jobs(cfg: Settings, rt: Runtime | None) -> GraphJobs:
    """The scheduled graph job: concept calls on the graph's own ledger and caps, with this process's keys."""
    paths = GraphPaths(cfg.state_dir)

    async def models() -> ModelClient:
        assert rt is not None
        ledger = await SpendLedger(PriceTable.load(), Caps.load(CONFIG_DIR / "graph-caps.toml"), paths.spend).open()
        return ModelClient(ledger, Routing.load(), rt.models.providers)

    try:
        raw = raw_store_from_settings(cfg)
    except RuntimeError:
        log.warning("graph backups disabled: raw store is not configured")
        raw = None
    return GraphJobs(paths, cfg.state_dir / "ingest.sqlite", models=models if rt is not None else None, raw=raw,
                     unit=GraphUnit())


def create_app(
    settings: Settings | None = None, store: Store | None = None, runtime: Runtime | None = None,
    library: LibraryClient | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = settings or Settings.from_env()
        redact.install(cfg.secret_values())
        app.state.settings = cfg
        rt = runtime
        if rt is None and store is None:
            rt = await build_runtime(cfg)
        app.state.runtime = rt
        app.state.store = rt.store if rt else store
        bulk_registry = getattr(app.state.store, "registry", None)
        app.state.library = library or (BulkLibraryClient(
            app.state.store, bulk_registry, raw_store_from_settings(cfg),
            JobStore(cfg.state_dir / "ingest.sqlite", default_period=default_cap_period()),
        ) if bulk_registry is not None else None) or StoreLibraryClient(
            app.state.store, discovery_log=rt.discovery.log if rt and rt.discovery else None,
            limits=rt.discovery.config.limits if rt and rt.discovery else None, raw_root=cfg.state_dir / "raw")
        if bulk_registry is not None and bulk_registry.is_empty() and app.state.store is not None:
            app.state.registry_backfill = asyncio.create_task(backfill_registry(app.state.store, bulk_registry))
        own_graph = rt is None or rt.graph is None
        app.state.graph = open_graph_service(cfg.state_dir, app.state.store) if own_graph else rt.graph
        app.state.graph_jobs = graph_jobs(cfg, rt)
        app.state.workers = WorkerRegistry(cfg.state_dir / "workers.sqlite") if rt else None
        app.state.manager = EpochManager(rt.runner, RemoteDispatcher(app.state.workers, rt.sink),
                                         pending_path=cfg.state_dir / "queue.json",
                                         hold=partial(billing_hold, rt)) if rt else None
        if app.state.manager is not None:
            app.state.manager.start()
        if rt is not None and runtime is None:
            rt.start_background()
        try:
            yield
        finally:
            if app.state.manager is not None:
                await app.state.manager.stop()
            if own_graph:
                app.state.graph.close()
            if rt is not None and runtime is None:
                await rt.close()
            if app.state.workers is not None:
                app.state.workers.close()

    app = FastAPI(title="research", version="0.1.0", lifespan=lifespan)
    logins = LoginBroker()

    def get_store(request: Request) -> Store:
        return request.app.state.store

    def get_runtime(request: Request) -> Runtime:
        rt = request.app.state.runtime
        if rt is None:
            raise HTTPException(503, "epoch runtime is not configured")
        return rt

    def require_token(request: Request, authorization: Annotated[str | None, Header()] = None) -> None:
        """The long-lived API token, or a browser session from the one-click login."""
        if authorization and authorization.startswith("Bearer ") and logins.valid_session(authorization[7:]):
            return
        _check_bearer(request.app.state.settings.api_token, authorization, "RESEARCH_API_TOKEN")

    def require_api_token(request: Request, authorization: Annotated[str | None, Header()] = None) -> None:
        _check_bearer(request.app.state.settings.api_token, authorization, "RESEARCH_API_TOKEN")

    def require_reviewer(request: Request, authorization: Annotated[str | None, Header()] = None) -> None:
        _check_bearer(request.app.state.settings.reviewer_token, authorization, "RESEARCH_REVIEWER_TOKEN")

    def require_developer(request: Request, authorization: Annotated[str | None, Header()] = None) -> None:
        _check_bearer(request.app.state.settings.developer_token, authorization, "RESEARCH_DEVELOPER_TOKEN")

    def get_autonomy(request: Request) -> AutonomyStore:
        return AutonomyStore(request.app.state.settings.state_dir)

    def get_manager(request: Request) -> EpochManager:
        mgr = request.app.state.manager
        if mgr is None:
            raise HTTPException(503, "epoch runtime is not configured")
        return mgr

    def get_citations(request: Request) -> CitationAgent:
        rt = request.app.state.runtime
        if rt is None or rt.citations is None:
            raise HTTPException(503, "the citation agent is not configured")
        return rt.citations

    StoreDep = Annotated[Store, Depends(get_store)]
    CitationsDep = Annotated[CitationAgent, Depends(get_citations)]
    RuntimeDep = Annotated[Runtime, Depends(get_runtime)]
    ManagerDep = Annotated[EpochManager, Depends(get_manager)]
    AutonomyDep = Annotated[AutonomyStore, Depends(get_autonomy)]
    auth = [Depends(require_token)]

    @app.post("/auth/login-code", dependencies=[Depends(require_api_token)])
    async def login_code() -> LoginCode:
        """For `research-dashboard`: a one-time code the browser receives in the URL fragment."""
        return LoginCode(code=logins.issue_code(), expires_in_s=CODE_TTL_S)

    @app.post("/auth/exchange")
    async def login_exchange(body: LoginExchange) -> LoginSession:
        session = logins.exchange(body.code)
        if session is None:
            raise HTTPException(401, "login code is invalid, used, or expired; run research-dashboard again")
        return LoginSession(token=session, expires_in_s=SESSION_TTL_S)

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        """No icon; answering keeps a 404 out of every page's console."""
        return Response(status_code=204)

    @app.get("/healthz")
    async def healthz() -> dict[str, object]:
        return {"ok": True, "corpora": CORPUS_NAMESPACES, "hidden_corpora": sorted(HIDDEN_CORPORA)}

    @app.post("/items", dependencies=auth)
    async def add_items(req: AddItemsRequest, store: StoreDep) -> AddItemsResponse:
        return await store.upsert(req)

    @app.get("/items/{item_id:path}", dependencies=auth)
    async def get_item(item_id: str, corpus: Corpus, store: StoreDep) -> ItemRecord:
        record = await store.get(corpus, item_id)
        if record is None:
            raise HTTPException(404, "item not found")
        return record

    @app.post("/search", dependencies=auth)
    async def search(req: SearchRequest, store: StoreDep) -> SearchResponse:
        return await store.search(req)

    @app.post("/warm", dependencies=auth)
    async def warm(req: WarmRequest, store: StoreDep) -> WarmResponse:
        return WarmResponse(namespaces=await store.warm(req.corpora))

    def page(path: Path, csp: str = CSP) -> HTMLResponse:
        return HTMLResponse(path.read_text(), headers={
            "Content-Security-Policy": csp, "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store",
        })

    @app.get("/ui/{name}", response_class=Response)
    async def dashboard_asset(name: str) -> Response:
        if name not in UI_ASSETS:
            raise HTTPException(404, "not found")
        return Response(DASHBOARD.with_name(name).read_text(), media_type=UI_ASSETS[name], headers={
            "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        return page(DASHBOARD)

    @app.get("/chat", response_class=HTMLResponse)
    async def chat_dashboard() -> HTMLResponse:
        return page(CHAT_DASHBOARD)

    @app.get("/library", response_class=HTMLResponse)
    async def library_dashboard() -> HTMLResponse:
        return page(LIBRARY_DASHBOARD, LIBRARY_CSP)

    app.include_router(chat_router(auth))
    app.include_router(library_router(auth))
    app.include_router(dashboard_router(auth))
    app.include_router(worker_router())

    @app.get("/graph", response_class=HTMLResponse)
    async def graph_dashboard() -> HTMLResponse:
        return page(GRAPH_DASHBOARD)

    app.include_router(graph_router(auth))

    @app.get("/status", dependencies=auth)
    async def status(rt: RuntimeDep, mgr: ManagerDep, corpus: str | None = None) -> dict[str, Any]:
        """``corpus`` scopes spend, epochs today, pace, the queue, output limits and paused topics to one research
        topic; caps stay global, with the topic's share of the rotation in ``topic``."""
        q = mgr.state(events=0)
        rev = git_revision(rt.settings.repo_dir)
        if corpus is not None and corpus not in CORPUS_NAMESPACES:
            raise HTTPException(400, "unknown corpus")
        mine = (await epoch_topics(rt, q)) if corpus else {}
        configs = {c.name: c.corpus for c in load_all()}
        pauses = [p for p in topic_pauses(await rt.sink.list_records(30), git_rev=rev, now=datetime.now(UTC))
                  if not corpus or configs.get(p.config_name) == corpus]
        share = topic_share(corpus) if corpus else 1.0
        spend = await rt.ledger.totals(corpus)
        truncs = [t for t in await rt.ledger.truncations(day=rt.ledger.today())
                  if not corpus or mine.get(t.epoch_id) == corpus]
        in_topic = (lambda sp: not corpus or sp.corpus == corpus)  # noqa: E731
        running = q.running if not corpus or q.running_corpus == corpus else None
        return {
            "git_rev": rev,
            "topic": {"corpus": corpus, "share": share, "day_usd": rt.ledger.caps.day_usd * share,
                      "month_usd": rt.ledger.caps.month_usd * share} if corpus else None,
            "paused_topics": [p.model_dump(mode="json") for p in pauses],
            "prompt_version": rt.prompts.version,
            "sandbox": rt.sandbox_mode,
            "providers": sorted(rt.models.providers),
            "routing": {role: r.model for role, r in rt.models.routing.agents.items()},
            "lab": {
                "tiers": {name: t.model_dump() for name, t in rt.models.routing.tiers.items()},
                "agents": {role: {"tier": r.tier, "model": r.model, "max_tokens": r.max_tokens}
                           for role, r in rt.models.routing.agents.items()},
            },
            "caps": rt.ledger.caps.model_dump(),
            "prices_confirmed": rt.ledger.prices.confirmed,
            "spend": spend,
            "epochs_today": await (rt.ledger.epochs_today_for(corpus) if corpus else rt.ledger.epochs_today()),
            "pace": await epoch_pace(rt, spend, corpus, share),
            "packs": pack_ingests(rt),
            "truncations_today": truncation_summary(truncs),
            "queue": {"paused": q.paused, "running": running, "running_corpus": q.running_corpus if running else None,
                      "running_target": q.running_target if running else None,
                      "queued": sum(map(in_topic, q.queued)), "held": sum(map(in_topic, q.held)),
                      "last_error": q.last_error if not corpus or (q.last_error or "").split(":", 1)[0] in
                      {e for e, c in mine.items() if c == corpus} else None},
            "provider_billing": rt.billing.status() if rt.billing else {"blocked": {}},
            "execution": {"default_target": mgr.dispatcher.registry.default_target() if mgr.dispatcher else "cloud"},
            "corpora": CORPUS_NAMESPACES,
            "hidden_corpora": sorted(HIDDEN_CORPORA),  # empty leftovers; the dashboard leaves them out
            "topics": [t.model_dump() for t in topics()],
            "core_crawl": {c: {"done": p.done, "total": p.total, "complete": p.complete} for c in CORPUS_NAMESPACES
                           if (p := core_progress(rt.settings.state_dir / "ingest.sqlite", c))},
            "github": {"repo": f"https://github.com/{GITHUB_REPO}",
                       "pulls": f"https://github.com/{GITHUB_REPO}/pulls"},
        }

    @app.post("/providers/billing/probe", dependencies=auth)
    async def probe_billing(rt: RuntimeDep, mgr: ManagerDep) -> dict[str, Any]:
        """One-token probe of each provider blocked for billing; held epochs are released once none is."""
        results = await rt.probe_billing()
        released = mgr.release_held() if rt.billing is not None and not rt.billing.is_blocked() else 0
        return {"results": results, "released": released,
                "provider_billing": rt.billing.status() if rt.billing else {"blocked": {}}}

    @app.get("/epoch-configs", dependencies=auth)
    async def epoch_configs(store: StoreDep) -> list[ConfigPreset]:
        """Each config with its start gate checked on the live corpus (the scheduler skips a config not ready)."""
        return await live_presets(store)

    @app.get("/live", dependencies=auth)
    async def live(rt: RuntimeDep, mgr: ManagerDep, events: int = 100, corpus: str | None = None) -> QueueState:
        """``corpus``: the running epoch and the events of one research topic only."""
        q = mgr.state(events=500 if corpus else min(max(events, 0), 500))
        if not corpus:
            return q
        mine = await epoch_topics(rt, q)
        keep = [e for e in q.events if mine.get(e.epoch_id) == corpus][-min(max(events, 0), 500):]
        other = q.running_corpus != corpus
        return q.model_copy(update={
            "events": keep, "running": None if other else q.running,
            "running_corpus": None if other else q.running_corpus,
            "running_target": None if other else q.running_target,
            "queued": [s for s in q.queued if s.corpus == corpus], "held": [s for s in q.held if s.corpus == corpus]})

    @app.get("/epochs", dependencies=auth)
    async def list_epochs(rt: RuntimeDep, limit: int = 50, corpus: str | None = None) -> list[EpochSummary]:
        """``corpus`` keeps one research topic's epochs."""
        records = await rt.sink.list_records(min(max(limit, 1), 500))
        return [summarize(r) for r in records if not corpus or r.spec.corpus == corpus]

    @app.get("/epochs/{epoch_id}", dependencies=auth)
    async def get_epoch(epoch_id: str, rt: RuntimeDep) -> EpochRecord:
        record = await rt.sink.load(epoch_id) if epoch_id.replace("-", "").isalnum() else None
        if record is None:
            raise HTTPException(404, "epoch not found")
        return record

    @app.get("/epochs/{epoch_id}/trace", dependencies=auth)
    async def get_trace(epoch_id: str, rt: RuntimeDep) -> list[dict[str, Any]]:
        if not epoch_id.replace("-", "").isalnum():
            raise HTTPException(404, "trace not found")
        path = rt.sink.traces / f"{epoch_id}.json"
        if not path.exists():
            raise HTTPException(404, "trace not found")
        return [
            {"seq": t["seq"], "at": t["at"], "role": t["role"], "model": t["body"].get("model"),
             "reasoning_kind": t["body"].get("reasoning_kind"), "reasoning": t["body"].get("reasoning"),
             "output": (t["body"].get("text") or "")[:20_000], "cost_usd": t["body"].get("cost_usd"),
             "input_tokens": t["body"].get("input_tokens"), "output_tokens": t["body"].get("output_tokens")}
            for t in json.loads(path.read_text()).get("traces", [])
        ]

    @app.get("/epochs/{epoch_id}/truncations", dependencies=auth)
    async def epoch_truncations(epoch_id: str, rt: RuntimeDep) -> list[TruncationRow]:
        """Calls in this epoch that hit their output limit, and the escalated retries that followed."""
        if not epoch_id.replace("-", "").isalnum():
            raise HTTPException(404, "epoch not found")
        return await rt.ledger.truncations(epoch_id)

    @app.get("/epochs/{epoch_id}/citations", dependencies=auth)
    async def epoch_citations(epoch_id: str, agent: CitationsDep) -> CitationReport:
        report = agent.stored_report(epoch_id) if epoch_id.replace("-", "").isalnum() else None
        if report is None:
            raise HTTPException(404, "no citation report for this epoch")
        return report

    @app.get("/epochs/{epoch_id}/bibliography", dependencies=auth, response_model=None)
    async def epoch_bibliography(epoch_id: str, agent: CitationsDep,
                                 format: Literal["bibtex", "csl"] = "bibtex") -> PlainTextResponse | list[Any]:
        report = agent.stored_report(epoch_id) if epoch_id.replace("-", "").isalnum() else None
        if report is None:
            raise HTTPException(404, "no citation report for this epoch")
        if format == "csl":
            return bibliography.csl_json(report.sources)
        return PlainTextResponse(bibliography.bibtex(report.sources), media_type="application/x-bibtex")

    @app.get("/citations/flagged", dependencies=auth)
    async def citations_flagged(agent: CitationsDep, rt: RuntimeDep, mgr: ManagerDep, limit: int = 100,
                                blocking_only: bool = False, corpus: str | None = None) -> list[FlaggedClaim]:
        """``corpus``: claims from that research topic's epochs only."""
        n = min(max(limit, 1), 500)
        rows = await agent.db.flagged(500 if corpus else n, blocking_only=blocking_only)
        if corpus:
            mine = await epoch_topics(rt, mgr.state(events=0))
            rows = [r for r in rows if r.epoch_id and mine.get(r.epoch_id) == corpus][:n]
        return rows

    @app.get("/citations/reports", dependencies=auth)
    async def citations_reports(agent: CitationsDep, limit: int = 50) -> list[CitationReport]:
        return await agent.db.latest_reports(min(max(limit, 1), 200))

    @app.get("/citations/reports/{report_id}", dependencies=auth)
    async def citation_report(report_id: str, agent: CitationsDep) -> CitationReport:
        report = await agent.db.report(report_id)
        if report is None:
            raise HTTPException(404, "report not found")
        return report

    @app.post("/citations/sweep", dependencies=auth)
    async def citations_sweep(rt: RuntimeDep, agent: CitationsDep) -> dict[str, int]:
        return await rt.sweep_citations()

    @app.post("/epochs", dependencies=auth)
    async def start_epoch(spec: EpochSpec, request: Request, rt: RuntimeDep, mgr: ManagerDep) -> EpochSpec:
        """``target`` overrides the dashboard's "Run next epoch on" for this epoch."""
        check_target(request.app.state.workers, spec.target)
        try:
            rt.ledger.check_confirmed()
        except SpendError as exc:
            raise HTTPException(409, str(exc)) from exc
        return mgr.submit(spec)

    @app.post("/queue/pause", dependencies=auth)
    async def pause(mgr: ManagerDep) -> dict[str, bool]:
        mgr.pause()
        return {"paused": True}

    @app.post("/queue/resume", dependencies=auth)
    async def resume(mgr: ManagerDep) -> dict[str, bool]:
        mgr.resume()
        return {"paused": False}

    @app.post("/queue/cancel", dependencies=auth)
    async def cancel(mgr: ManagerDep) -> dict[str, bool]:
        return {"cancelled": mgr.cancel_current()}

    @app.post("/caps", dependencies=auth)
    async def lower_caps(update: CapsUpdate, rt: RuntimeDep) -> dict[str, Any]:
        """Lower caps for this process. Raising above config/caps.toml is refused."""
        try:
            caps = rt.ledger.lower_caps(**update.model_dump(exclude_none=True))
        except SpendError as exc:
            raise HTTPException(403, str(exc)) from exc
        return caps.model_dump()

    @app.get("/discovery", dependencies=auth)
    async def discovery_log(rt: RuntimeDep, limit: int = 50, corpus: str | None = None) -> dict[str, Any]:
        if rt.discovery is None:
            raise HTTPException(503, "discovery is not configured")
        n = min(max(limit, 1), 500)
        out = await rt.discovery.log.recent(500 if corpus else n)
        if corpus:
            out = {k: [r for r in rows if r.get("corpus") == corpus][:n] for k, rows in out.items()}
        return out

    @app.post("/discovery", dependencies=auth)
    async def discover(req: DiscoverRequest, rt: RuntimeDep) -> DiscoverResult:
        if rt.discovery is None:
            raise HTTPException(503, "discovery is not configured")
        try:
            return await rt.discovery.discover(req, requested_by="api")
        except DiscoveryRefused as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/internal/review/complete", dependencies=[Depends(require_reviewer)])
    async def review_complete(req: ReviewCompleteRequest, rt: RuntimeDep) -> ReviewCompleteResponse:
        """Model proxy for the keyless reviewer process. The role is the faculty chair (`review`) or the
        faculty reader, never anything else, and the call is reserved against the caps like any other;
        the reviewer cannot choose a model or raise spend."""
        completion = await rt.models.complete(f"review:{req.epoch_id}", req.role, req.system, req.user)
        return ReviewCompleteResponse(text=completion.text)

    @app.post("/internal/dev/complete", dependencies=[Depends(require_developer)])
    async def dev_complete(req: ReviewCompleteRequest, rt: RuntimeDep) -> ReviewCompleteResponse:
        """Model proxy for the keyless developer process. Same rules as the review proxy: the role is
        fixed to `developer` and every call is reserved against the caps under `dev:{epoch_id}`."""
        completion = await rt.models.complete(f"dev:{req.epoch_id}", "developer", req.system, req.user)
        return ReviewCompleteResponse(text=completion.text)

    @app.get("/autonomy", dependencies=auth)
    async def autonomy(request: Request, store: AutonomyDep, mgr: ManagerDep,
                       corpus: str | None = None) -> AutonomyView:
        """``corpus``: checkpoints about another topic's epochs are left out; system-wide ones (rollbacks, the
        protected core) concern every topic and stay."""
        checkpoints = store.open_checkpoints()
        rt = request.app.state.runtime
        if corpus and rt is not None:
            mine = await epoch_topics(rt, mgr.state(events=0))
            checkpoints = [cp for cp in checkpoints
                           if (eid := checkpoint_epoch(cp)) is None or mine.get(eid) == corpus]
        return AutonomyView(control=store.control(), scheduler=store.status(), checkpoints=checkpoints,
                            digest_days=store.digest_days())

    @app.post("/autonomy/pause", dependencies=auth)
    async def autonomy_pause(body: AutonomyAction, store: AutonomyDep) -> Control:
        """Finish what is running; start no new epoch, dev cycle, or merge."""
        return store.set_control(paused=True, reason=body.reason or "paused from the dashboard")

    @app.post("/autonomy/kill", dependencies=auth)
    async def autonomy_kill(body: AutonomyAction, request: Request, store: AutonomyDep) -> Control:
        """Kill switch: the scheduler stops doing anything, the epoch queue pauses, and the running epoch
        is cancelled (its record is still written)."""
        ctl = store.set_control(killed=True, paused=True, reason=body.reason or "killed from the dashboard")
        mgr = request.app.state.manager
        if mgr is not None:
            mgr.pause()
            mgr.cancel_current()
        store.append_digest(f"kill switch: {ctl.reason}")
        return ctl

    @app.post("/autonomy/resume", dependencies=auth)
    async def autonomy_resume(request: Request, store: AutonomyDep) -> Control:
        was_killed = store.control().killed
        ctl = store.set_control(paused=False, killed=False, reason="")
        mgr = request.app.state.manager
        if was_killed and mgr is not None:
            mgr.resume()
        store.append_digest("resumed from the dashboard" + (" after the kill switch" if was_killed else ""))
        return ctl

    @app.post("/autonomy/checkpoints/{checkpoint_id}/resolve", dependencies=auth)
    async def resolve_checkpoint(checkpoint_id: str, body: ResolveCheckpoint, store: AutonomyDep) -> Checkpoint:
        cp = store.resolve_checkpoint(checkpoint_id, body.note) if checkpoint_id.isalnum() else None
        if cp is None:
            raise HTTPException(404, "open checkpoint not found")
        store.append_digest(f"Illya resolved checkpoint {cp.id} ({cp.kind}): {body.note or 'no note'}")
        return cp

    @app.get("/autonomy/digest/{day}", dependencies=auth, response_class=PlainTextResponse)
    async def digest(day: str, store: AutonomyDep) -> PlainTextResponse:
        text = store.digest(day)
        if text is None:
            raise HTTPException(404, "no digest for that day")
        return PlainTextResponse(text)

    return app


def main() -> None:
    settings = Settings.from_env()
    uvicorn.run(create_app(settings), host=settings.bind_host, port=settings.port, log_level="info")
