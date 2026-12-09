"""The developer agent (``research-developer``): after an epoch, propose code changes to allowlisted
modules. Like the reviewer, it runs as its own process with no provider keys and no git token; it
refuses to start if it finds one. Model calls go through the service's ``/internal/dev/complete``
proxy (role ``developer``), so the model client and the spend caps apply.

It reads the epoch record, the reviewer's proposal, and allowlisted source files, and writes
``{out}/{epoch_id}.json`` (a ``CodeProposal``). It never runs the code it writes and never touches
git: the scheduler's bot opens the PR, and CI decides.

    python -m research.selfdev.developer --epoch 20261209T120000Z-abc123
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import logging
import os
from pathlib import Path
from typing import Protocol

import httpx

from research.agents.review import review_messages
from research.epoch import EpochRecord, git_revision
from research.models import ReviewProposal
from research.models_client import parse_json
from research.prompting import PromptLibrary
from research.redact import redact
from research.review_worker import FORBIDDEN_ENV
from research.selfdev.guard import (
    BRANCH_PREFIX,
    FileChange,
    allowlisted,
    evaluate,
    parse_unified_diff,
    protected_kind,
    scan_lines,
)
from research.selfdev.models import CheckpointRequest, CodeChange, CodeProposal, DeveloperReply

log = logging.getLogger("research.selfdev.developer")
SYSTEM_PROMPT = Path(__file__).with_name("developer.md")
DEVELOPER_FORBIDDEN_ENV = (*FORBIDDEN_ENV, "RESEARCH_REVIEWER_TOKEN")
CONTEXT_CHARS = 80_000
SCAN_ROOTS = ("src/research/agents", "src/research/tools", "src/research/discovery", "src/research/retrieval",
              "prompts", "dashboard", "notebooks/templates", "tests/dev")


class DeveloperEnvironmentError(RuntimeError):
    pass


def assert_clean_environment(env: dict[str, str] | None = None) -> None:
    env = dict(os.environ) if env is None else env
    found = sorted(name for name in DEVELOPER_FORBIDDEN_ENV if env.get(name))
    if found:
        raise DeveloperEnvironmentError(f"developer must not hold these credentials: {', '.join(found)}")


class DevModel(Protocol):
    async def complete(self, epoch_id: str, system: str, user: str) -> str: ...


class HttpDevModel:
    def __init__(self, base_url: str, token: str, *, client: httpx.AsyncClient | None = None) -> None:
        self._url = base_url.rstrip("/") + "/internal/dev/complete"
        self._headers = {"Authorization": f"Bearer {token}"}
        self._client = client or httpx.AsyncClient(timeout=900)

    async def complete(self, epoch_id: str, system: str, user: str) -> str:
        resp = await self._client.post(self._url, headers=self._headers,
                                       json={"epoch_id": epoch_id, "system": system, "user": user})
        resp.raise_for_status()
        return resp.json()["text"]


def editable_files(repo: Path) -> list[str]:
    out = []
    for root in SCAN_ROOTS:
        base = repo / root
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            rel = p.relative_to(repo).as_posix()
            if p.is_file() and "__pycache__" not in rel and allowlisted(rel):
                out.append(rel)
    return out


def _mentioned(path: str, notes: list[str]) -> bool:
    stem = Path(path).stem
    return any(path in n or (len(stem) > 3 and stem in n) for n in notes)


def developer_messages(record: EpochRecord, review: ReviewProposal | None, repo: Path,
                       lib: PromptLibrary) -> tuple[str, str]:
    system = f"{lib.header}\n\n{SYSTEM_PROMPT.read_text().strip()}"
    _, review_user = review_messages(lib, record)
    epoch_summary = review_user.split("\n\nCurrent editable prompt bodies:", 1)[0]
    files = editable_files(repo)
    notes = (review.code_notes + review.tool_notes + review.failed) if review else []
    ordered = sorted(files, key=lambda p: (not _mentioned(p, notes), not p.startswith("src/"), p))
    budget, shown = CONTEXT_CHARS, {}
    for path in ordered:
        text = (repo / path).read_text(errors="replace")
        if len(text) <= budget:
            shown[path] = text
            budget -= len(text)
    index = [f"{p} ({(repo / p).stat().st_size} bytes){'' if p in shown else ' [not shown]'}" for p in files]
    reviewer = review.model_dump(exclude={"prompt_edits"}) if review else None
    user = (
        f"{epoch_summary}\n\n"
        f"Reviewer proposal (prompt edits omitted):\n{json.dumps(reviewer, indent=1)}\n\n"
        f"Editable files:\n" + "\n".join(index) + "\n\n"
        f"File contents:\n{json.dumps(shown, indent=1)}\n\n"
        "Return JSON matching DeveloperReply."
    )
    return system, user


def unified(path: str, old: str | None, new: str) -> str:
    """A git-style diff for one file, so CI and the developer parse the same thing."""
    a = [] if old is None else old.splitlines(keepends=True)
    b = new.splitlines(keepends=True)
    if a == b:
        return ""
    body = difflib.unified_diff(a, b, fromfile="/dev/null" if old is None else f"a/{path}", tofile=f"b/{path}",
                                lineterm="\n")
    lines = [ln if ln.endswith("\n") else ln + "\n" for ln in body]
    return f"diff --git a/{path} b/{path}\n" + "".join(lines)


def _bump_version(repo: Path, changes: list[CodeChange]) -> list[CodeChange]:
    changes = [c for c in changes if c.path != "prompts/VERSION"]
    if any(c.path.startswith("prompts/") and c.path.endswith(".md") for c in changes):
        current = int((repo / "prompts" / "VERSION").read_text().strip())
        changes.append(CodeChange(path="prompts/VERSION", content=f"{current + 1}\n"))
    return changes


def finalize(reply: DeveloperReply, record: EpochRecord, repo: Path, secrets: list[str] | None = None) -> CodeProposal:
    """Enforce the rules the model cannot waive: allowlist, forbidden patterns, the VERSION bump."""
    secrets = secrets or []
    kept: list[CodeChange] = []
    rejected: list[str] = []
    checkpoints = [CheckpointRequest(kind=protected_kind(r.path) or "protected_core",
                                     detail=redact(f"{r.path}: {r.why}", secrets))
                   for r in reply.protected_requests]
    for change in reply.changes:
        path = change.path.strip().lstrip("/")
        if not allowlisted(path):
            rejected.append(f"{path}: not allowlisted")
            checkpoints.append(CheckpointRequest(kind=protected_kind(path) or "protected_core",
                                                 detail=f"developer tried to edit {path}"))
            continue
        target = repo / path
        old = target.read_text() if target.exists() else None
        diff = unified(path, old, change.content)
        if not diff:
            continue
        (fc,) = parse_unified_diff(diff) or [FileChange(path=path)]
        findings, cps = scan_lines(path, fc.added)
        if findings:
            rejected += [f"{f.path}: {f.rule}: {f.line}" for f in findings]
            checkpoints += [CheckpointRequest(kind=k, detail=f"{path} adds an external URL") for k in sorted(cps)]
            continue
        kept.append(CodeChange(path=path, content=redact(change.content, secrets)))
    kept = _bump_version(repo, kept)
    diff = "".join(unified(c.path, (repo / c.path).read_text() if (repo / c.path).exists() else None, c.content)
                   for c in kept)
    branch = f"{BRANCH_PREFIX}{record.epoch_id}"
    verdict = evaluate(parse_unified_diff(diff), branch) if kept else None
    return CodeProposal(epoch_id=record.epoch_id, branch=branch, base_rev=git_revision(repo),
                        summary=redact(reply.summary, secrets), rationale=redact(reply.rationale, secrets),
                        changes=kept, diff=diff, verdict=verdict, rejected=rejected, checkpoints=checkpoints)


async def run_developer(model: DevModel, record: EpochRecord, review: ReviewProposal | None, repo: Path,
                        lib: PromptLibrary | None = None, *, attempts: int = 2) -> CodeProposal:
    lib = lib or PromptLibrary(repo / "prompts")
    system, user = developer_messages(record, review, repo, lib)
    error = ""
    for _ in range(attempts):
        text = await model.complete(record.epoch_id, system, user + (f"\n\nRejected: {error}" if error else ""))
        try:
            return finalize(DeveloperReply.model_validate(parse_json(text)), record, repo)
        except (ValueError, TypeError) as exc:
            error = str(exc)[:1000]
    return finalize(DeveloperReply(summary="no proposal", rationale=f"developer output invalid: {error}"),
                    record, repo)


def write_proposal(out_dir: Path, proposal: CodeProposal) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{proposal.epoch_id}.json"
    path.write_text(proposal.model_dump_json(indent=1) + "\n")
    return path


def load_review(reviews: Path, epoch_id: str) -> ReviewProposal | None:
    path = reviews / f"{epoch_id}.json"
    return ReviewProposal.model_validate_json(path.read_text()) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epoch", required=True)
    parser.add_argument("--records", type=Path, default=Path("state/records"))
    parser.add_argument("--reviews", type=Path, default=Path("reviews"))
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("state/selfdev/proposals"))
    parser.add_argument("--service", default=os.environ.get("RESEARCH_SERVICE_URL", "http://127.0.0.1:8710"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    token = os.environ.pop("RESEARCH_DEVELOPER_TOKEN", "")
    assert_clean_environment()
    if not token:
        raise SystemExit("RESEARCH_DEVELOPER_TOKEN is required")
    if not args.epoch.replace("-", "").isalnum():
        raise SystemExit("invalid epoch id")
    record = EpochRecord.model_validate_json((args.records / f"{args.epoch}.record.json").read_text())
    proposal = asyncio.run(run_developer(HttpDevModel(args.service, token), record,
                                         load_review(args.reviews, args.epoch), args.repo))
    path = write_proposal(args.out, proposal)
    log.info("developer %s: %d changes, %d rejected -> %s", args.epoch, len(proposal.changes),
             len(proposal.rejected), path)


if __name__ == "__main__":
    main()

