"""Automated spot-check of concept extraction, the scheduled graph job, and its API trigger. No network."""

import asyncio
import json
import re

from fastapi.testclient import TestClient
from pydantic import SecretStr

from agentfakes import seeded_store
from research.api import create_app
from research.bulk.jobs import JobStore
from research.bulk.rawstore import LocalRawStore
from research.config import Settings
from research.graph.audit import AUDIT_ROLE, extract_checked
from research.graph.concepts import ROLE, ConceptStore, ExtractionSettings
from research.graph.nightly import GraphJobRequest, GraphJobs
from research.graph.source import JobStoreSource
from research.graph.store import GraphPaths
from research.models_client import ModelClient, ProviderReply, Route, Routing
from research.spend import Caps, ModelPrice, PriceTable, SpendLedger
from test_graph import TOKEN, ConceptProvider, H, job_store, meta

ITEM = re.compile(r"^([CR]\d+):", re.M)


class LabProvider(ConceptProvider):
    """Extractor and auditor in one fake provider; the auditor rejects concept items when ``strict``."""

    def __init__(self, *, reject_concepts: bool = False) -> None:
        super().__init__()
        self.reject_concepts = reject_concepts
        self.audits: list[list[str]] = []

    async def complete(self, *, model: str, system: str, user: str, max_tokens: int) -> ProviderReply:
        if not system.startswith("You audit"):
            return await super().complete(model=model, system=system, user=user, max_tokens=max_tokens)
        items = ITEM.findall(user)
        self.audits.append(items)
        verdicts = [{"item": i, "ok": not (self.reject_concepts and i.startswith("C")), "reason": "checked"}
                    for i in items]
        return ProviderReply(text=json.dumps({"verdicts": verdicts}), input_tokens=200, output_tokens=100)


def routing(auditor_family: str = "anthropic") -> Routing:
    return Routing(
        agents={ROLE: Route(model="extractor-model", max_tokens=1200, expected_output_tokens=300),
                AUDIT_ROLE: Route(model="auditor-model", max_tokens=2000, expected_output_tokens=500)},
        families={"extractor-model": "deepseek", "auditor-model": auditor_family})


async def lab_client(tmp_path, provider, **routing_kw) -> ModelClient:
    prices = PriceTable(confirmed=True, models={
        "extractor-model": ModelPrice(provider="fake", input=1.0, output=2.0),
        "auditor-model": ModelPrice(provider="fake", input=2.0, output=10.0)})
    caps = Caps(confirmed=True, epoch_usd=5.0, day_usd=20.0, month_usd=100.0, epochs_per_day=4)
    ledger = await SpendLedger(prices, caps, tmp_path / "graph" / "graph-spend.sqlite").open()
    return ModelClient(ledger, routing(**routing_kw), {"fake": provider})


CHECK = ExtractionSettings(concurrency=2, spot_check_over=5, spot_check_sample=4)


async def test_spot_check_passes_then_extraction_continues(tmp_path):
    works = JobStoreSource(job_store(tmp_path)).works()
    provider = LabProvider()
    models = await lab_client(tmp_path, provider)
    store = ConceptStore(GraphPaths(tmp_path).concepts)
    report = await extract_checked(works, store, models, run_id="r1", settings=CHECK)
    assert report.audit is not None and report.audit.passed and report.audit.sample == 4
    assert report.audit.precision == 1.0 and report.audit.auditor_model == "auditor-model"
    assert len(provider.audits) == 4 and report.stopped is None
    assert report.extracted == 13 == len(store.done())  # every in-corpus abstract with text
    assert store.latest_audit("extractor-model")["passed"] is True
    again = await extract_checked(works, store, models, run_id="r2", settings=CHECK)
    assert again.audit is None and len(provider.audits) == 4  # a pass is recorded once per model and version
    store.close()
    await models.ledger.close()


async def test_failed_spot_check_quarantines_and_stops(tmp_path):
    works = JobStoreSource(job_store(tmp_path)).works()
    provider = LabProvider(reject_concepts=True)
    models = await lab_client(tmp_path, provider)
    store = ConceptStore(GraphPaths(tmp_path).concepts)
    report = await extract_checked(works, store, models, run_id="r1", settings=CHECK)
    assert report.audit is not None and not report.audit.passed and report.audit.precision < 0.9
    assert report.stopped.startswith("spot-check failed") and report.extracted == 4
    assert store.done() == set() and store.counts() == {"rejected": 4}  # builds ignore quarantined work
    calls = len(provider.calls)
    later = await extract_checked(works, store, models, run_id="r2", settings=CHECK)
    assert later.stopped.startswith("spot-check failed for extractor-model") and len(provider.calls) == calls
    provider.reject_concepts = False
    redo = await extract_checked(works, store, models, run_id="r3", settings=CHECK, reaudit=True)
    assert redo.audit.passed and len(store.done()) == 13
    store.close()
    await models.ledger.close()


async def test_spot_check_needs_an_independent_family_and_only_runs_past_the_threshold(tmp_path):
    works = JobStoreSource(job_store(tmp_path)).works()
    provider = LabProvider()
    models = await lab_client(tmp_path, provider, auditor_family="deepseek")
    store = ConceptStore(GraphPaths(tmp_path).concepts)
    report = await extract_checked(works, store, models, run_id="r1", settings=CHECK)
    assert report.stopped.startswith("spot-check unavailable") and report.extracted == 0 and not provider.calls
    small = await extract_checked(works, store, models, run_id="r2", settings=CHECK.model_copy(
        update={"spot_check_over": 100}))
    assert small.audit is None and small.extracted == 13 and not provider.audits
    store.close()
    await models.ledger.close()


async def test_job_builds_skips_when_unchanged_and_rebuilds_when_the_crawl_adds_papers(tmp_path):
    db = job_store(tmp_path)
    raw = LocalRawStore(tmp_path / "raw")
    jobs = GraphJobs(GraphPaths(tmp_path), db, raw=raw)
    first = await jobs.run(GraphJobRequest(concepts=False))
    assert first.status == "done" and first.build.in_corpus == 13 and first.backup_objects > 5
    assert await raw.exists(f"graph/{first.build.build_id}/papers.parquet")
    same = await jobs.run(GraphJobRequest(concepts=False))
    assert same.status == "skipped" and "no new papers" in same.reason
    crawl = JobStore(db)
    job_id = crawl.list_jobs()[0].job_id
    crawl.add_papers(job_id, 1, [("W50", meta("W50", "New crawl paper on inter-area modes", ["W1"]), 1)])
    crawl.mark(job_id, "W50", "stored")
    crawl.close()
    grown = await jobs.run(GraphJobRequest(concepts=False))
    assert grown.status == "done" and grown.build.in_corpus == 14
    assert jobs.last().job_id == grown.job_id
    forced = await jobs.run(GraphJobRequest(concepts=False, force=True, backup=False))
    assert forced.status == "done" and forced.backup_objects == 0


async def test_nightly_job_runs_incremental_concepts_behind_the_spot_check(tmp_path):
    db = job_store(tmp_path)
    paths = GraphPaths(tmp_path)
    provider = LabProvider()

    async def models():
        return await lab_client(tmp_path, provider)

    jobs = GraphJobs(paths, db, models=models, settings=CHECK)
    result = await jobs.run(GraphJobRequest())
    assert result.status == "done" and result.concepts.extracted == 13 and result.concepts.audit.passed
    assert result.build.concepts > 0
    quiet = await jobs.run(GraphJobRequest())
    assert quiet.status == "skipped" and quiet.concepts.extracted == 0  # incremental: nothing new to pay for
    missing = await GraphJobs(paths, tmp_path / "nope.sqlite").run(GraphJobRequest())
    assert missing.status == "skipped" and "no bulk job store" in missing.reason


async def test_trigger_runs_one_job_at_a_time(tmp_path):
    jobs = GraphJobs(GraphPaths(tmp_path), job_store(tmp_path))
    first = jobs.trigger(GraphJobRequest(concepts=False))
    second = jobs.trigger(GraphJobRequest(concepts=False))
    assert first.started.status == "running" and second.started.job_id == first.started.job_id
    done = await jobs.wait()
    assert done.status == "done" and jobs.trigger(GraphJobRequest(concepts=False)).previous.job_id == done.job_id
    await jobs.wait()


async def test_api_triggers_the_job(tmp_path):
    job_store(tmp_path)
    settings = Settings(api_token=SecretStr(TOKEN), state_dir=tmp_path, repo_dir=tmp_path)
    store, _ = await seeded_store()
    with TestClient(create_app(settings, store=store)) as c:
        assert c.post("/graph/jobs", json={"concepts": False}).status_code == 401
        r = c.post("/graph/jobs", json={"concepts": False}, headers=H)
        assert r.status_code == 200 and r.json()["started"]["status"] in ("running", "done")
        for _ in range(200):
            last = c.get("/graph/jobs", headers=H).json()
            if last and last["status"] != "running":
                break
            await asyncio.sleep(0.05)
        assert last["status"] == "done" and last["build"]["in_corpus"] == 13
        assert c.get("/graph/status", headers=H).json()["built"]
