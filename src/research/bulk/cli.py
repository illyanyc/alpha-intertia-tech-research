"""``research-bulk``: create, run, and inspect bulk-ingest jobs.

    research-bulk start --name pilot --corpus energy-grid --cap 50 --hops 1   # creates a queued job
    research-bulk start --name wm-core --corpus world-models --cap 20          # [specs.world-models] in ingest.toml
    research-bulk worker                                                       # runs queued jobs, resumes paused
    research-bulk status [JOB_ID]
    research-bulk pause JOB_ID | resume JOB_ID

Run with the service env file: ``deploy/run-with-env.sh ~/.config/research/service.env -- research-bulk worker``.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import assert_never

import httpx

from research.bulk.backfill import backfill_registry
from research.bulk.fetch import USER_AGENT, LegitFetcher
from research.bulk.jobs import JobStore, default_cap_period
from research.bulk.openalex import OpenAlexClient
from research.bulk.pipeline import BulkIngest, FetchSources, IngestConfig
from research.bulk.rawstore import raw_store_from_settings
from research.bulk.sources import ApiLimiter, CrossrefDois, OstiSource, Source, UnpaywallSource
from research.citations import manifest
from research.citations.db import CitationDB
from research.config import Settings
from research.embedder import HttpEmbedder
from research.runtime import build_store
from research.store import CORPUS_NAMESPACES

log = logging.getLogger("research.bulk")


def job_store(settings: Settings) -> JobStore:
    return JobStore(settings.state_dir / "ingest.sqlite", default_period=default_cap_period())


async def build(settings: Settings, config: IngestConfig) -> tuple[BulkIngest, httpx.AsyncClient]:
    store = build_store(settings)
    # The citation check blocks any cited source missing from the raw-file manifest; the API records
    # its own writes, and this process must record the crawl's.
    citations = await CitationDB(settings.state_dir / "citations.sqlite").open()
    store.add_upsert_listener(manifest.upsert_recorder(citations))
    url = settings.embedder_bulk_url or settings.embedder_url
    if not url:
        raise SystemExit("EMBEDDER_BULK_URL or EMBEDDER_URL is required")
    token = settings.embedder_token.get_secret_value() if settings.embedder_token else None
    embedder = HttpEmbedder(url, token=token, batch_size=config.batching.embed_batch)
    http = httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, timeout=httpx.Timeout(60.0, connect=15.0))
    key = settings.openalex_api_key.get_secret_value() if settings.openalex_api_key else None
    contact = settings.discovery_contact_email or "illya@alphainertia.com"
    openalex = OpenAlexClient(mailto=contact, api_key=key)
    assert store.registry is not None
    fetcher = LegitFetcher(client=http, sources=fetch_sources(config.fetch, http, contact),
                           follow_landings=config.fetch.follow_landings)
    ingest = BulkIngest(
        jobs=job_store(settings), store=store, registry=store.registry,  # type: ignore[arg-type]
        raw=raw_store_from_settings(settings), embedder=embedder, openalex=openalex,
        fetcher=fetcher, config=config, gpu=bool(settings.embedder_bulk_url),
    )
    return ingest, http


def fetch_sources(cfg: FetchSources, http: httpx.AsyncClient, contact: str) -> list[Source]:
    limiter = ApiLimiter(dict(cfg.intervals_s))
    crossref = CrossrefDois(http, limiter, contact) if cfg.crossref_dois else None
    out: list[Source] = []
    for name in cfg.sources:
        match name:
            case "unpaywall":
                out.append(UnpaywallSource(http, limiter, contact, crossref))
            case "osti":
                out.append(OstiSource(http, limiter))
            case _:
                assert_never(name)
    return out


async def worker(settings: Settings, config: IngestConfig, once: bool = False) -> None:
    lock_path = settings.state_dir / "ingest-worker.lock"
    lock = lock_path.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log.info("another ingest worker holds %s; exiting", lock_path)
        return
    ingest, http = await build(settings, config)
    ingest.snapshot_dir = settings.state_dir / "snapshots"
    running: dict[str, asyncio.Task[str]] = {}

    async def run_job(job_id: str, name: str) -> str:
        log.info("running job %s (%s)", job_id, name)
        # Keep a Mac awake only while a job runs; the assertion ends with this process or the job.
        awake = (subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])  # noqa: S603, ASYNC220
                 if sys.platform == "darwin" else None)
        try:
            status = await ingest.run(job_id)
        finally:
            if awake is not None:
                awake.terminate()
        log.info("job %s -> %s", job_id, status)
        return status

    # Runnable jobs run concurrently; they share the fetcher's per-host rate limits and the embedder.
    try:
        while True:
            for job_id, task in list(running.items()):
                if task.done():
                    del running[job_id]
                    if not task.cancelled() and task.exception() is not None:
                        log.error("job %s crashed", job_id, exc_info=task.exception())
            for job in ingest.jobs.list_jobs():
                if job.status in ("queued", "running") and job.job_id not in running:
                    running[job.job_id] = asyncio.create_task(run_job(job.job_id, job.name))
            if once:
                await asyncio.gather(*running.values(), return_exceptions=True)
                return
            await asyncio.sleep(15)
    finally:
        for task in running.values():
            task.cancel()
        await asyncio.gather(*running.values(), return_exceptions=True)
        await http.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("start")
    st.add_argument("--name", required=True)
    st.add_argument("--corpus", default="energy-grid", choices=sorted(CORPUS_NAMESPACES))
    st.add_argument("--cap", type=float, default=None)
    st.add_argument("--hops", type=int, default=None)
    st.add_argument("--max-core", type=int, default=None)
    w = sub.add_parser("worker")
    w.add_argument("--once", action="store_true")
    s = sub.add_parser("status")
    s.add_argument("job_id", nargs="?")
    for name in ("pause", "resume"):
        sub.add_parser(name).add_argument("job_id")
    imp = sub.add_parser("import-snapshot")
    imp.add_argument("job_id")
    imp.add_argument("--hop", type=int, required=True)
    imp.add_argument("--file", type=Path, required=True)
    se = sub.add_parser("set")
    se.add_argument("job_id")
    se.add_argument("--cap", type=float, default=None)
    se.add_argument("--cap-period", choices=("day", "total"), default=None,
                    help="day: --cap is a budget per ET day; total: over the job's life")
    se.add_argument("--hops", type=int, default=None)
    se.add_argument("--metadata-source", choices=("api", "snapshot"), default=None)
    sub.add_parser("backfill-registry")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings.from_env()
    config = IngestConfig.load()
    jobs = job_store(settings)
    match args.cmd:
        case "start":
            overrides = {k: v for k, v in (("hops", args.hops), ("max_core", args.max_core)) if v is not None}
            spec = config.spec_for(args.corpus).model_copy(update=overrides)
            job_id = jobs.create(args.name, args.corpus, {"spec": spec.model_dump()},
                                 args.cap if args.cap is not None else config.caps.job_usd_default)
            print(job_id)
        case "worker":
            asyncio.run(worker(settings, config, once=args.once))
        case "status":
            out = [jobs.summary(args.job_id)] if args.job_id else jobs.list_jobs()
            print(json.dumps([j.model_dump() for j in out if j], indent=1))
        case "pause":
            jobs.set(args.job_id, status="paused")
        case "resume":
            jobs.set(args.job_id, status="queued", last_error=None)
        case "import-snapshot":
            target = settings.state_dir / "snapshots" / args.job_id / f"hop{args.hop}.jsonl.gz"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.file, target)
            jobs.set(args.job_id, status="queued", last_error=None)
            print(target)
        case "set":
            job = jobs.summary(args.job_id)
            if job is None:
                raise SystemExit("no such job")
            if args.cap is not None:
                jobs.set(args.job_id, cap_usd=args.cap)
            if args.cap_period is not None:
                jobs.set(args.job_id, cap_period=args.cap_period)
            updates = {k: v for k, v in (("hops", args.hops), ("metadata_source", args.metadata_source))
                       if v is not None}
            if updates:
                spec = {**(job.params.get("spec") or config.spec_for(job.corpus).model_dump()), **updates}
                jobs.set(args.job_id, params=json.dumps({**job.params, "spec": spec}))
            print(json.dumps(jobs.summary(args.job_id).model_dump(include={"job_id", "status", "spend", "params"})))
        case "backfill-registry":
            store = build_store(settings)
            assert store.registry is not None
            print(json.dumps(asyncio.run(backfill_registry(store, store.registry))))
        case _:
            parser.print_help()
            sys.exit(2)


if __name__ == "__main__":
    main()
