"""``research-graph``: build the citation-and-concept graph, extract concepts, back up, inspect.

    research-graph build [--job JOB_ID ...] [--no-concepts] [--backup]   # free: no model or API calls
    research-graph concepts [--limit N] [--reaudit] [--job JOB_ID ...]     # undergrad tier, automated spot-check
    research-graph job [--no-concepts] [--force]                          # the scheduled job, run by hand
    research-graph unit-job JOB_ID                                        # body of research-graph@JOB_ID.service
    research-graph backup [BUILD_ID]                                      # Parquet to the private bucket
    research-graph status
    research-graph gaps [--concept LABEL] [--cluster N] [-n 20]

The scheduler triggers the same job through the API (``POST /graph/jobs``) on hosts with
``RESEARCH_GRAPH_SCHEDULE=1``. Inputs come from the bulk ingest's job store (``state/ingest.sqlite``).
Run with the service env file:
``deploy/run-with-env.sh ~/.config/research/service.env -- research-graph build --backup``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from research.bulk.rawstore import raw_store_from_settings
from research.config import Settings
from research.graph.audit import extract_checked
from research.graph.backup import backup_build
from research.graph.build import build_from_paths
from research.graph.concepts import ConceptStore, load_settings
from research.graph.nightly import GraphJobRequest, GraphJobResult, GraphJobs
from research.graph.service import GraphService
from research.graph.source import JobStoreSource
from research.graph.store import GraphPaths, new_build_id
from research.models_client import ModelClient, Routing, build_providers
from research.spend import CONFIG_DIR, Caps, PriceTable, SpendLedger

log = logging.getLogger("research.graph")


def source(settings: Settings, jobs: list[str] | None) -> JobStoreSource:
    path = settings.state_dir / "ingest.sqlite"
    if not path.exists():
        raise SystemExit(f"no bulk job store at {path}; run research-bulk first")
    return JobStoreSource(path, jobs or None)


async def graph_models(settings: Settings, paths: GraphPaths) -> ModelClient:
    """A model client on the graph's own ledger and caps, never the epoch ledger."""
    ledger = await SpendLedger(PriceTable.load(), Caps.load(CONFIG_DIR / "graph-caps.toml"), paths.spend).open()
    providers = build_providers(settings.provider_keys(), modal_urls=settings.modal_model_api_urls)
    return ModelClient(ledger, Routing.load(), providers)


async def run_concepts(settings: Settings, args: argparse.Namespace) -> None:
    paths = GraphPaths(settings.state_dir)
    works = source(settings, args.job).works()
    models = await graph_models(settings, paths)
    store = ConceptStore(paths.concepts)
    try:
        report = await extract_checked(works, store, models, run_id=new_build_id(), settings=load_settings(),
                                       limit=args.limit, reaudit=args.reaudit)
    finally:
        store.close()
        await models.ledger.close()
    print(report.model_dump_json(indent=1))


def cli_jobs(settings: Settings) -> GraphJobs:
    paths = GraphPaths(settings.state_dir)
    return GraphJobs(paths, settings.state_dir / "ingest.sqlite", models=lambda: graph_models(settings, paths),
                     raw=raw_store_from_settings(settings))


async def run_job(settings: Settings, args: argparse.Namespace) -> None:
    result = await cli_jobs(settings).run(GraphJobRequest(concepts=not args.no_concepts, force=args.force))
    print(result.model_dump_json(indent=1))


async def run_unit_job(settings: Settings, job_id: str) -> GraphJobResult:
    result = await cli_jobs(settings).run_unit_job(job_id)
    print(result.model_dump_json(indent=1))
    return result


async def run_backup(settings: Settings, build_id: str | None) -> None:
    paths = GraphPaths(settings.state_dir)
    build_id = build_id or paths.current()
    if build_id is None:
        raise SystemExit("no graph build yet")
    manifest = await backup_build(paths.build_file(build_id), build_id, raw_store_from_settings(settings))
    print(manifest.model_dump_json(indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--job", action="append", help="limit to these bulk job ids (default: every job)")
    b.add_argument("--no-concepts", action="store_true")
    b.add_argument("--backup", action="store_true", help="copy the build to the raw store as Parquet")
    c = sub.add_parser("concepts")
    c.add_argument("--job", action="append")
    c.add_argument("--limit", type=int, default=None)
    c.add_argument("--reaudit", action="store_true",
                   help="run the spot-check again after a failed one (same model and extractor version)")
    j = sub.add_parser("job")
    j.add_argument("--no-concepts", action="store_true")
    j.add_argument("--force", action="store_true")
    u = sub.add_parser("unit-job")
    u.add_argument("job_id")
    bk = sub.add_parser("backup")
    bk.add_argument("build_id", nargs="?")
    sub.add_parser("status")
    g = sub.add_parser("gaps")
    g.add_argument("--concept")
    g.add_argument("--cluster", type=int)
    g.add_argument("-n", type=int, default=20)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings.from_env()
    paths = GraphPaths(settings.state_dir)
    match args.cmd:
        case "build":
            summary = build_from_paths(paths, source(settings, args.job), with_concepts=not args.no_concepts)
            print(summary.model_dump_json(indent=1))
            if args.backup:
                asyncio.run(run_backup(settings, summary.build_id))
        case "concepts":
            asyncio.run(run_concepts(settings, args))
        case "job":
            asyncio.run(run_job(settings, args))
        case "unit-job":
            if asyncio.run(run_unit_job(settings, args.job_id)).status == "failed":
                sys.exit(1)
        case "backup":
            asyncio.run(run_backup(settings, args.build_id))
        case "status":
            svc = GraphService(paths)
            try:
                print(svc.status().model_dump_json(indent=1))
            finally:
                svc.close()
        case "gaps":
            svc = GraphService(paths)
            try:
                gaps = svc.gaps(concept=args.concept, cluster=args.cluster, n=args.n)
                print(json.dumps([gap.model_dump() for gap in gaps], indent=1))
            finally:
                svc.close()
        case _:
            parser.print_help()
            sys.exit(2)


if __name__ == "__main__":
    main()
