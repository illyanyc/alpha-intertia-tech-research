"""``research-citations``: run the citation sweep from a shell, or read a report.

    research-citations sweep                 # past epochs and rooms; the same caps as the service
    research-citations backfill-manifest     # record every source already in the namespaces
    research-citations report EPOCH_ID       # the stored JSON report
    research-citations bib EPOCH_ID [--csl]  # BibTeX, or CSL JSON

Reads the same environment and state directory as the service.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from research import redact
from research.citations import bibliography, manifest
from research.citations.db import CitationDB
from research.citations.models import CitationReport
from research.config import Settings
from research.runtime import build_runtime, build_store


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="research-citations", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("sweep", help="check past epochs and room messages that have no current report")
    sub.add_parser("backfill-manifest", help="record every source already in the corpus namespaces")
    report = sub.add_parser("report", help="print an epoch's citation report")
    report.add_argument("epoch_id")
    bib = sub.add_parser("bib", help="print an epoch's bibliography")
    bib.add_argument("epoch_id")
    bib.add_argument("--csl", action="store_true", help="CSL JSON instead of BibTeX")
    return p.parse_args(argv)


def _stored(settings: Settings, epoch_id: str) -> CitationReport:
    path = settings.state_dir / "records" / f"{epoch_id}.citations.json"
    if not path.exists():
        sys.exit(f"no citation report for {epoch_id}")
    return CitationReport.model_validate_json(path.read_text())


async def run(args: argparse.Namespace) -> None:
    settings = Settings.from_env()
    redact.install(settings.secret_values())
    if args.command == "report":
        print(_stored(settings, args.epoch_id).model_dump_json(indent=1))
        return
    if args.command == "bib":
        report = _stored(settings, args.epoch_id)
        print(json.dumps(bibliography.csl_json(report.sources), indent=1) if args.csl
              else bibliography.bibtex(report.sources), end="")
        return
    if args.command == "backfill-manifest":
        db = await CitationDB(settings.state_dir / "citations.sqlite").open()
        try:
            print(json.dumps({"sources": await manifest.backfill(build_store(settings), db)}))
        finally:
            await db.close()
        return
    rt = await build_runtime(settings)
    try:
        print(json.dumps(await rt.sweep_citations()))
    finally:
        await rt.close()


def main(argv: list[str] | None = None) -> None:
    asyncio.run(run(parse_args(argv)))


if __name__ == "__main__":
    main()
