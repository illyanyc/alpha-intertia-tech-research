"""Leanstral 1.5 nightly batch (optional, off by default).

Locked Lean statements that the Sonnet first pass could not prove are queued here. When
``[lean_batch] enabled = true`` in ``config/models.toml`` and a Leanstral endpoint is deployed on a
Modal H200 (``deploy/modal/leanstral_app.py``), the nightly run sends the queue there under a hard
time limit. The GPU cost is held against the spend caps before the call (``max_minutes`` at the
hourly rate) and settled to the elapsed time, capped at the hold.

Leanstral sees only the locked statements. Its proofs prove nothing until they compile in the
sandbox with the same static check and ``#print axioms`` rule as the epoch's Lean gate.

    research-lean-batch            # run the queue once (exits at once when disabled); see lean_batch_cli
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, Field

from research.gates import build_lean_file, evaluate_lean_output, static_lean_check, theorem_name
from research.lab.settings import LeanBatchSettings
from research.models import utcnow
from research.sandbox import JobSpec, SandboxClient
from research.spend import SpendLedger


class LeanJob(BaseModel):
    epoch_id: str
    claim: str
    statement: str
    queued_at: datetime = Field(default_factory=utcnow)


class LeanProofResult(BaseModel):
    statement: str
    proof: str | None = None
    error: str | None = None
    status: Literal["unverified", "proved", "failed"] = "unverified"


class LeanBatchRun(BaseModel):
    status: Literal["disabled", "empty", "ran", "error"]
    jobs: int = 0
    proved: int = 0
    usd: float = 0.0
    error: str | None = None


class LeanBatchBackend(Protocol):
    async def prove(self, statements: list[str], *, timeout_s: int) -> list[LeanProofResult]: ...


class HttpLeanstralBackend:
    """Calls the deployed Modal web endpoint with Modal proxy auth. Modal never holds provider keys."""

    def __init__(self, url: str, token_id: str, token_secret: str, *, client: httpx.AsyncClient | None = None) -> None:
        self._url = url
        self._headers = {"Modal-Key": token_id, "Modal-Secret": token_secret}
        self._client = client or httpx.AsyncClient(timeout=3600)

    async def prove(self, statements: list[str], *, timeout_s: int) -> list[LeanProofResult]:
        resp = await self._client.post(self._url, headers=self._headers,
                                       json={"statements": statements, "timeout_s": timeout_s},
                                       timeout=timeout_s + 60)
        resp.raise_for_status()
        return [LeanProofResult.model_validate(r) for r in resp.json()["results"]]


class LeanBatchQueue:
    """JSONL queue and results under ``state/lean-batch``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.queue = root / "queue.jsonl"
        self.results = root / "results.jsonl"

    def pending(self) -> list[LeanJob]:
        if not self.queue.exists():
            return []
        return [LeanJob.model_validate_json(line) for line in self.queue.read_text().splitlines() if line.strip()]

    def add(self, jobs: list[LeanJob]) -> list[LeanJob]:
        """Queue jobs whose statement is not already queued. Returns what was added."""
        known = {j.statement for j in self.pending()}
        new = [j for j in jobs if j.statement not in known and not known.add(j.statement)]
        if new:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.queue.open("a") as f:
                f.writelines(j.model_dump_json() + "\n" for j in new)
        return new

    def finish(self, results: list[LeanProofResult]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.results.open("a") as f:
            f.writelines(r.model_dump_json() + "\n" for r in results)
        done = {r.statement for r in results}
        left = [j for j in self.pending() if j.statement not in done]
        self.queue.write_text("".join(j.model_dump_json() + "\n" for j in left))


async def compile_proofs(sandbox: SandboxClient, results: list[LeanProofResult],
                         *, timeout_s: int = 900) -> list[LeanProofResult]:
    """A Leanstral proof counts only after it compiles in the sandbox under the gate's rules."""
    out = []
    for r in results:
        if not r.proof:
            out.append(r.model_copy(update={"status": "failed", "error": r.error or "no proof"}))
            continue
        text = build_lean_file(r.statement, r.proof)
        reason = static_lean_check(text, r.statement)
        ok = False
        if reason is None:
            result = await sandbox.run(JobSpec(kind="lean", entry="Claim.lean", files={"Claim.lean": text},
                                               timeout_s=timeout_s))
            ok, reason = evaluate_lean_output(result, theorem_name(r.statement))
        out.append(r.model_copy(update={"status": "proved" if ok else "failed", "error": None if ok else reason}))
    return out


async def run_nightly(
    queue: LeanBatchQueue,
    backend: LeanBatchBackend | None,
    ledger: SpendLedger,
    settings: LeanBatchSettings,
    *,
    sandbox: SandboxClient | None = None,
) -> LeanBatchRun:
    if not settings.enabled:
        return LeanBatchRun(status="disabled")
    jobs = queue.pending()
    if not jobs:
        return LeanBatchRun(status="empty")
    if backend is None:
        return LeanBatchRun(status="error", jobs=len(jobs), error="no Leanstral endpoint configured")
    key = f"lean-batch-{datetime.now(UTC).date().isoformat()}"
    hold = await ledger.hold(key, settings.model, settings.hold_usd())
    limit_s = settings.max_minutes * 60
    started = time.monotonic()
    try:
        results = await asyncio.wait_for(backend.prove([j.statement for j in jobs], timeout_s=limit_s),
                                         timeout=limit_s + 30)
    except Exception as exc:  # noqa: BLE001 - a failed batch is recorded; the queue stays for the next night
        usd = await ledger.settle_hold(hold, hold.usd)
        return LeanBatchRun(status="error", jobs=len(jobs), usd=usd, error=f"{type(exc).__name__}: {exc}"[:500])
    elapsed_usd = settings.usd_per_hour * (time.monotonic() - started) / 3600
    usd = await ledger.settle_hold(hold, min(hold.usd, round(elapsed_usd, 6)))
    if sandbox is not None:
        results = await compile_proofs(sandbox, results)
    queue.finish(results)
    return LeanBatchRun(status="ran", jobs=len(jobs), proved=sum(r.status == "proved" for r in results), usd=usd)
