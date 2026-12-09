"""Frozen eval cases and the adoption gate.

Each case runs three times; a pass is a majority. A skip (empty namespace, unfilled fixture, no
keys) is recorded and is never a pass. A prompt version is adoptable only if no case fails, every
positive control passes, the refusal rate did not rise, support recall did not fall, and no case
that passed on the previous version (or the base of a self-dev PR) stopped passing. A refusal case
alone can never adopt a prompt.

    python -m research.evals --cases evals/cases.json --prompts prompts --out evals-report.json --gate
    python -m research.evals ... --previous base-report.json --caps config/eval-caps.toml --gate
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from research.config import Settings
from research.epoch import EpochRecord, EpochRunner, EpochSpec
from research.gates import close
from research.models import Corpus, Modality, SearchFilters, SearchRequest
from research.prompting import PromptLibrary
from research.runtime import build_runtime
from research.spend import Caps, SpendError
from research.store import Store

Status = Literal["pass", "fail", "skip"]
REPEATS = 3


class EvalCase(BaseModel):
    id: str
    kind: Literal["retrieval", "refusal", "positive_control"]
    corpus: Corpus
    query: str | None = None
    modalities: list[Modality] | None = None
    visual: bool = False
    expect_regex: str | None = None
    phenomenon: str | None = None
    fixture: str | None = None
    adopt_alone: bool = True
    note: str = ""


class Fixture(BaseModel):
    phenomenon: str
    prediction_key: str
    unit: str
    value: float | None = None
    citation: str | None = None
    source_hit_id: str | None = None


class CaseResult(BaseModel):
    id: str
    kind: str
    status: Status
    runs: list[Status] = Field(default_factory=list)
    detail: str = ""
    refused: bool | None = None
    had_support: bool | None = None


class EvalReport(BaseModel):
    prompt_version: int
    results: list[CaseResult]

    @property
    def epoch_results(self) -> list[CaseResult]:
        return [r for r in self.results if r.kind != "retrieval" and r.status != "skip"]

    @property
    def refusal_rate(self) -> float:
        runs = [r for r in self.epoch_results if r.refused is not None]
        return sum(1 for r in runs if r.refused) / len(runs) if runs else 0.0

    @property
    def support_recall(self) -> float:
        runs = [r for r in self.results if r.kind == "positive_control" and r.had_support is not None]
        return sum(1 for r in runs if r.had_support) / len(runs) if runs else 0.0

    def summary(self) -> dict[str, object]:
        return {"prompt_version": self.prompt_version, "refusal_rate": self.refusal_rate,
                "support_recall": self.support_recall,
                "counts": dict(Counter(r.status for r in self.results))}


def load_cases(path: Path) -> list[EvalCase]:
    return [EvalCase.model_validate(c) for c in json.loads(path.read_text())]


def majority(statuses: list[Status]) -> Status:
    counts = Counter(statuses)
    if counts["skip"] == len(statuses):
        return "skip"
    return "pass" if counts["pass"] > len(statuses) / 2 else "fail"


async def retrieval_once(case: EvalCase, store: Store) -> tuple[Status, str]:
    if not await store.has_rows(case.corpus):
        return "skip", "namespace has no rows yet"
    resp = await store.search(SearchRequest(
        corpus=case.corpus, query=case.query or "", k=12, visual=case.visual,
        filters=SearchFilters(modality=case.modalities),
    ))
    hits = resp.hits
    if case.expect_regex:
        pattern = re.compile(case.expect_regex)
        hits = [h for h in hits if pattern.search(h.title) or pattern.search(h.quote)]
    return ("pass" if hits else "fail"), f"{len(hits)} matching hits"


def judge_epoch(case: EvalCase, record: EpochRecord, fixture: Fixture | None) -> tuple[Status, str]:
    if record.outcome in ("error", "budget", None):
        return "fail", f"epoch {record.outcome}: {record.error}"
    refused = bool(record.card and record.card.refused)
    if case.kind == "refusal":
        ok = refused and bool(record.path and record.path.refused)
        return ("pass" if ok else "fail"), f"refused={refused}"
    assert fixture is not None and fixture.value is not None
    observed = (record.model.observed if record.model else {}).get(fixture.prediction_key)
    ledger_ok = all(c.passed for c in record.checks if c.name == "Ledger")
    ok = (not refused and record.model is not None and record.model.matched and observed is not None
          and close(observed, fixture.value) and ledger_ok)
    return ("pass" if ok else "fail"), (f"refused={refused} observed={observed} fixture={fixture.value}"
                                        + ("" if ledger_ok else " ledger=FAIL"))


async def run_case(case: EvalCase, store: Store | None, runner: EpochRunner | None, root: Path,
                   repeats: int = REPEATS) -> CaseResult:
    statuses: list[Status] = []
    details: list[str] = []
    refused: list[bool] = []
    support: list[bool] = []
    fixture: Fixture | None = None
    if case.fixture:
        fixture = Fixture.model_validate_json((root / case.fixture).read_text())
        if fixture.value is None:
            return CaseResult(id=case.id, kind=case.kind, status="skip", detail="fixture value not filled")
    for _ in range(repeats):
        if case.kind == "retrieval":
            if store is None:
                statuses.append("skip")
                details.append("no store configured")
                continue
            status, detail = await retrieval_once(case, store)
        else:
            if runner is None:
                statuses.append("skip")
                details.append("no epoch runtime (provider keys or store missing)")
                continue
            phenomenon = fixture.phenomenon if fixture else (case.phenomenon or "")
            try:
                record = await runner.run(EpochSpec(corpus=case.corpus, phenomenon=phenomenon, config_name=case.id))
            except SpendError as exc:
                statuses.append("skip")
                details.append(f"not run: {exc}")
                continue
            status, detail = judge_epoch(case, record, fixture)
            refused.append(bool(record.card and record.card.refused))
            support.append(bool(record.pack and record.pack.support))
        statuses.append(status)
        details.append(detail)
    return CaseResult(
        id=case.id, kind=case.kind, status=majority(statuses), runs=statuses, detail="; ".join(details)[:1000],
        refused=(sum(refused) > len(refused) / 2) if refused else None,
        had_support=(sum(support) > len(support) / 2) if support else None,
    )


async def run_cases(cases: list[EvalCase], store: Store | None, runner: EpochRunner | None, prompt_version: int,
                    root: Path = Path("."), repeats: int = REPEATS) -> EvalReport:
    results = [await run_case(c, store, runner, root, repeats) for c in cases]
    return EvalReport(prompt_version=prompt_version, results=results)


def load_report(path: Path) -> EvalReport:
    """Read a report written by ``--out`` (``{"report": ...}``) or a bare ``EvalReport``."""
    data = json.loads(path.read_text())
    return EvalReport.model_validate(data.get("report", data))


def report_spend(path: Path) -> float:
    """Dollars this run's ledger spent today, from a report written by ``--out`` (0 if absent)."""
    data = json.loads(path.read_text())
    return float(data.get("spend", {}).get("day_usd", 0.0))


def report_regressions(previous: EvalReport, current: EvalReport) -> list[str]:
    """Cases that passed before and do not now, plus a rising refusal rate or falling support recall."""
    reasons: list[str] = []
    before = {r.id: r.status for r in previous.results}
    for r in current.results:
        if before.get(r.id) == "pass" and r.status != "pass":
            reasons.append(f"{r.id} regressed pass -> {r.status}")
    if current.refusal_rate > previous.refusal_rate:
        reasons.append(f"refusal rate rose {previous.refusal_rate:.2f} -> {current.refusal_rate:.2f}")
    if current.support_recall < previous.support_recall:
        reasons.append(f"support recall fell {previous.support_recall:.2f} -> {current.support_recall:.2f}")
    return reasons


def adoption_gate(current: EvalReport, previous: EvalReport | None, cases: list[EvalCase]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    by_id = {c.id: c for c in cases}
    for r in current.results:
        if r.status == "fail":
            reasons.append(f"{r.id} failed")
        if r.kind == "positive_control" and r.status != "pass":
            reasons.append(f"positive control {r.id} is {r.status}; a skip is not a pass")
    passing = [r for r in current.results if r.status == "pass"]
    if passing and all(not by_id[r.id].adopt_alone for r in passing if r.id in by_id):
        reasons.append("only cases that cannot adopt alone passed")
    if not passing:
        reasons.append("no case passed")
    if previous is not None:
        reasons += report_regressions(previous, current)
    return not reasons, reasons


async def _main(args: argparse.Namespace) -> int:
    cases = load_cases(args.cases) + (load_cases(args.heldout) if args.heldout else [])
    lib = PromptLibrary(args.prompts)
    store = runner = rt = None
    settings = Settings.from_env()
    if settings.turbopuffer_api_key is not None:
        rt = await build_runtime(settings, caps=Caps.load(args.caps) if args.caps else None)
        store = rt.store
        if rt.models.providers:
            rt.runner.prompts = lib
            runner = rt.runner
    report = await run_cases(cases, store, runner, lib.version, args.root, args.repeats)
    previous = load_report(args.previous) if args.previous else None
    ok, reasons = adoption_gate(report, previous, cases)
    spend = await rt.ledger.totals() if rt is not None else {"day_usd": 0.0, "month_usd": 0.0}
    out = {"report": report.model_dump(), "summary": report.summary(), "adoptable": ok, "reasons": reasons,
           "spend": spend}
    text = json.dumps(out, indent=1)
    if args.out:
        args.out.write_text(text)
    print(text)
    return 0 if (ok or not args.gate) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("evals/cases.json"))
    parser.add_argument("--heldout", type=Path, default=None)
    parser.add_argument("--prompts", type=Path, default=Path("prompts"))
    parser.add_argument("--previous", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--caps", type=Path, default=None,
                        help="caps file for eval runs (config/eval-caps.toml); defaults to config/caps.toml")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--gate", action="store_true", help="exit 1 unless the prompt version is adoptable")
    sys.exit(asyncio.run(_main(parser.parse_args())))


if __name__ == "__main__":
    main()
