"""``research-discover``: run discovery from a shell, or list what it added.

    research-discover run --corpus negative-energy "quantum inequalities" --max 10
    research-discover run --corpus energy-grid "forced oscillation data center" --dry-run
    research-discover recent --limit 20

Reads the same environment as the service (TURBOPUFFER_API_KEY, EMBEDDER_URL, RESEARCH_STATE_DIR, and the
optional DISCOVERY_CONTACT_EMAIL, OPENALEX_API_KEY, S2_API_KEY, CORE_API_KEY). Shares the service's state
directory, so its calls count against the same daily limits and spend caps.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import sys
from typing import get_args

from research import redact
from research.config import Settings
from research.discovery import DiscoverRequest, DiscoveryRefused, build_discovery
from research.discovery.log import DiscoveryLog
from research.discovery.models import ALL_SOURCES
from research.models import Corpus
from research.runtime import build_store
from research.spend import Caps, PriceTable, SpendLedger


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="research-discover", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="search, admit, and add new documents")
    run.add_argument("query")
    run.add_argument("--corpus", required=True, choices=get_args(Corpus))
    run.add_argument("--max", type=int, default=10, dest="max_results")
    run.add_argument("--sources", default="", help=f"comma list from {','.join(ALL_SOURCES)}")
    run.add_argument("--abstracts-only", action="store_true")
    run.add_argument("--dry-run", action="store_true", help="report what would be added; write nothing")
    run.add_argument("--json", action="store_true")
    recent = sub.add_parser("recent", help="list recent discovery runs and added documents")
    recent.add_argument("--limit", type=int, default=20)
    recent.add_argument("--json", action="store_true")
    return p.parse_args(argv)


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    req = DiscoverRequest(
        corpus=args.corpus, query=args.query, max_results=args.max_results, full_text=not args.abstracts_only,
        dry_run=args.dry_run, sources=[s for s in args.sources.split(",") if s] or None,
    )
    ledger = await SpendLedger(PriceTable.load(), Caps.load(), settings.state_dir / "spend.sqlite").open()
    service = await build_discovery(settings, build_store(settings), ledger=ledger)
    try:
        result = await service.discover(req, requested_by=f"cli:{getpass.getuser()}")
    except DiscoveryRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    finally:
        await service.close()
        await ledger.close()
    if args.json:
        print(result.model_dump_json(indent=1))
        return 0
    verb = "would add" if result.dry_run else "added"
    print(f"{result.namespace}: {verb} {len(result.added)}, skipped {len(result.skipped)} (run {result.run_id})")
    for d in result.added:
        print(f"  + [{d.modality} x{d.rows}] {d.title} ({d.year}) {d.url or d.source_key} license={d.license}")
    for s in result.skipped:
        print(f"  - {s.title[:90]}: {s.reason}")
    for name, err in result.source_errors.items():
        print(f"  ! {name}: {err}")
    return 0


async def _recent(args: argparse.Namespace, settings: Settings) -> int:
    log = await DiscoveryLog(settings.state_dir / "discovery.sqlite").open()
    try:
        data = await log.recent(args.limit)
    finally:
        await log.close()
    if args.json:
        print(json.dumps(data, indent=1))
        return 0
    for d in data["docs"]:
        print(f"{d['fetched_at'][:19]}  {d['namespace']:<16} {d['modality']:<8} {d['title'][:80]}  "
              f"[{d['source']}; {d['license'] or 'unknown'}; by {d['requested_by']}]")
    return 0


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = Settings.from_env()
    redact.install(settings.secret_values())
    handler = _run if args.command == "run" else _recent
    raise SystemExit(asyncio.run(handler(args, settings)))
