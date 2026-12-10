"""Path allowlist and content guard for developer (self-rewrite) PRs. CI runs it from ``main`` on
the PR diff as data; the developer runs the same rules before it writes a proposal.

A ``selfdev/`` PR is eligible for auto-merge only if every changed path is allowlisted, none is
protected core, no added line matches a forbidden pattern, and an edited prompt bumps
``prompts/VERSION`` by one. Protected paths win over the allowlist. Anything else needs Illya.

    git diff --no-renames BASE HEAD | python -m research.selfdev.guard --branch selfdev/x
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

BRANCH_PREFIX = "selfdev/"
REVERT_PREFIX = "selfdev/revert-"

Checkpoint = Literal["protected_core", "cap_increase", "new_paid_resource"]

ALLOWLIST: tuple[re.Pattern[str], ...] = tuple(re.compile(p) for p in (
    r"^src/research/agents/[a-z0-9_]+\.py$",
    r"^src/research/tools/[a-z0-9_/]+\.py$",
    r"^src/research/discovery/[a-z0-9_/]+\.py$",
    r"^src/research/retrieval/[a-z0-9_/]+\.py$",
    r"^prompts/[A-Za-z0-9_\-]+\.md$",
    r"^prompts/VERSION$",
    r"^dashboard/[A-Za-z0-9_\-/]+\.(html|css|js)$",
    r"^notebooks/templates/[A-Za-z0-9_\-/]+\.(ipynb|py|md|json)$",
    r"^tests/dev/test_[a-z0-9_]+\.py$",
))

# Protected core. Order matters only for the checkpoint kind; any match makes the path protected.
PROTECTED: tuple[tuple[re.Pattern[str], Checkpoint], ...] = tuple((re.compile(p), kind) for p, kind in (
    (r"^config/(caps|prices|eval-caps|graph-caps|rooms)\.toml$", "cap_increase"),
    (r"^config/(models|discovery)\.toml$", "new_paid_resource"),
    (r"^(pyproject\.toml|uv\.lock)$", "new_paid_resource"),
    (r"^deploy/", "new_paid_resource"),
    (r"^config/", "protected_core"),
    (r"^\.github/", "protected_core"),
    (r"^evals/", "protected_core"),
    (r"^sandbox/", "protected_core"),
    (r"^prompts/HEADER\.md$", "protected_core"),
    # The lab's referee, PI, and faculty prompts are part of the audit, like the independence rule.
    (r"^prompts/(pi|validator|faculty)\.md$", "protected_core"),
    # The citation agent is a runner gate, like Lean and the blinded model: its prompt and code.
    (r"^prompts/citation[A-Za-z0-9_\-]*\.md$", "protected_core"),
    (r"^src/research/citations/", "protected_core"),
    (r"^src/research/lab/", "protected_core"),
    # Execution targets: worker tokens, leases, and the model proxy that reserves against the ledger.
    (r"^src/research/workers/", "protected_core"),
    (r"^scripts/", "protected_core"),
    (r"^\.env", "protected_core"),
    (r"^\.gitignore$", "protected_core"),
    (r"^src/research/selfdev/", "protected_core"),
    (r"^src/research/(spend|models_client|config|redact|gates|sandbox|sandbox_worker|checks|evals|epoch|"
     r"prompting|promptgate|api|runtime|review_worker|queue|ledger|verification)\.py$", "protected_core"),
    (r"^src/research/agents/(review|lean|modeling)\.py$", "protected_core"),
    (r"^src/research/discovery/service\.py$", "protected_core"),
    # The guardrails on agent-opened rooms (limits, budget clamps, recursion depth).
    (r"^src/research/chat/broker\.py$", "protected_core"),
))

_PY_FORBIDDEN = tuple((re.compile(p), why) for p, why in (
    (r"\bos\.environ\b|\bgetenv\b|\bputenv\b", "reads or writes the environment (secrets)"),
    (r"\bsubprocess\b|\bos\.(system|popen|exec\w*|spawn\w*|fork)\b|\bpty\b", "starts processes"),
    (r"\bsocket\b|\bctypes\b|\bpickle\b|\bmarshal\b", "low-level I/O or deserialization"),
    (r"(?<![\w.])(eval|exec|compile)\s*\(|__import__|\bimportlib\b|\bbuiltins\b", "dynamic code"),
    (r"\bget_secret_value\b|\bSecretStr\b|\bapi_key\b|\b\w*_TOKEN\b|\b\w*_API_KEY\b", "touches credentials"),
    (r"\._client\b|\.providers\b|\bbuild_providers\b|\bProvider\(", "bypasses the model client"),
    (r"\bledger\.(reserve|settle|hold|release|lower_caps|start_epoch|_\w+)|\.caps\s*=(?!=)|\bprices\.models\[",
     "touches spend"),
    (r"\bshutil\b|\.unlink\(|\brmtree\b|\.write_bytes\(|\.chmod\(", "file-system mutation"),
    (r"\bresearch\.(selfdev|config|redact|sandbox|sandbox_worker|gates|evals|api|runtime|ledger|verification)\b|"
     r"\bresearch\.spend\b(?!\s+import\s+(estimate_tokens|SpendError|BudgetExceeded)(\s*,\s*"
     r"(estimate_tokens|SpendError|BudgetExceeded))*\s*$)", "imports protected internals"),
    (r"(?<![\w.])(getattr|setattr|delattr|globals|locals|vars)\s*\(|__dict__|__class__|__subclasses__|"
     r"__globals__|__code__|\bsys\.modules\b", "reflection"),
    (r"^\s*(import|from)\s+(os|sys|io|threading|multiprocessing|signal|inspect|gc|tempfile)\b",
     "imports a process or file-system module"),
    (r"(?<![\w.])open\s*\(|\bpathlib\b|(?<![\w.])Path\s*\(|/proc/|\.read_text\(", "reads files"),
    (r"\b(httpx|aiohttp|urllib|requests|websockets)\b", "adds a network client (possible new paid resource)"),
))
_WEB_FORBIDDEN = tuple((re.compile(p, re.I), why) for p, why in (
    (r"\binnerHTML\b|\binsertAdjacentHTML\b|\bouterHTML\b|document\.write", "unsafe HTML sink"),
    (r"(?<![\w.])eval\s*\(|new\s+Function\b|setTimeout\s*\(\s*['\"]", "dynamic code"),
    (r"\blocalStorage\b|\bindexedDB\b|document\.cookie", "persists the token"),
    (r"<script[^>]+src=|<link[^>]+href=\s*['\"]?https?:|@import", "loads external resources"),
))
_URL = re.compile(r"https?://[^\s'\"<>)]+")
_NOTEBOOK_FORBIDDEN = _PY_FORBIDDEN[:4]


class Finding(BaseModel):
    path: str
    rule: str
    line: str = ""


class GuardVerdict(BaseModel):
    branch: str
    selfdev: bool
    revert: bool
    eligible: bool
    paths: list[str]
    protected: list[str] = Field(default_factory=list)
    not_allowlisted: list[str] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    checkpoints: list[Checkpoint] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


@dataclass
class FileChange:
    path: str
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    binary: bool = False
    deleted: bool = False


def protected_kind(path: str) -> Checkpoint | None:
    for rx, kind in PROTECTED:
        if rx.search(path):
            return kind
    return None


def allowlisted(path: str) -> bool:
    return protected_kind(path) is None and any(rx.match(path) for rx in ALLOWLIST) and ".." not in path


def parse_unified_diff(text: str) -> list[FileChange]:
    """Parse ``git diff --no-renames`` output into per-file added and removed lines."""
    changes: list[FileChange] = []
    current: FileChange | None = None
    old_path = ""
    for line in text.splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"^diff --git a/(.+?) b/(.+)$", line)
            current = FileChange(path=m.group(2) if m else line[11:])
            changes.append(current)
            if m and m.group(1) != m.group(2):  # a rename or copy also touches the old path
                changes.append(FileChange(path=m.group(1), deleted=True))
            continue
        if current is None:
            continue
        if line.startswith("--- "):
            old_path = line[6:] if line.startswith("--- a/") else ""
        elif line.startswith("+++ "):
            if line == "+++ /dev/null":
                current.deleted = True
                current.path = old_path or current.path
            elif line.startswith("+++ b/"):
                current.path = line[6:]
        elif line.startswith("Binary files "):
            current.binary = True
        elif line.startswith("+"):
            current.added.append(line[1:])
        elif line.startswith("-"):
            current.removed.append(line[1:])
    return changes


def scan_lines(path: str, lines: list[str]) -> tuple[list[Finding], set[Checkpoint]]:
    findings: list[Finding] = []
    checkpoints: set[Checkpoint] = set()
    if path.endswith(".py"):
        rules = _PY_FORBIDDEN
    elif path.endswith((".html", ".css", ".js")):
        rules = _WEB_FORBIDDEN
    elif path.endswith(".ipynb"):
        rules = _NOTEBOOK_FORBIDDEN
    else:
        return findings, checkpoints
    for line in lines:
        code = line.split("#", 1)[0] if path.endswith(".py") else line
        for rx, why in rules:
            if rx.search(code):
                findings.append(Finding(path=path, rule=why, line=line.strip()[:200]))
        if path.endswith(".py") and _URL.search(line):
            findings.append(Finding(path=path, rule="adds an external URL (possible new paid resource)",
                                    line=line.strip()[:200]))
    if any("paid resource" in f.rule for f in findings):
        checkpoints.add("new_paid_resource")
    return findings, checkpoints


def _version_bump_ok(changes: list[FileChange]) -> bool:
    version = next((c for c in changes if c.path == "prompts/VERSION"), None)
    if version is None:
        return False
    try:
        old = int("".join(version.removed).strip())
        new = int("".join(version.added).strip())
    except ValueError:
        return False
    return new == old + 1


def evaluate(changes: list[FileChange], branch: str) -> GuardVerdict:
    selfdev = branch.startswith(BRANCH_PREFIX)
    revert = branch.startswith(REVERT_PREFIX)
    verdict = GuardVerdict(branch=branch, selfdev=selfdev, revert=revert, eligible=False,
                           paths=sorted({c.path for c in changes}))
    checkpoints: set[Checkpoint] = set()
    for c in changes:
        kind = protected_kind(c.path)
        if kind is not None:
            verdict.protected.append(c.path)
            checkpoints.add(kind)
            continue
        if not allowlisted(c.path):
            verdict.not_allowlisted.append(c.path)
            checkpoints.add("protected_core")
            continue
        if c.binary:
            verdict.findings.append(Finding(path=c.path, rule="binary file"))
        found, cps = scan_lines(c.path, c.added)
        verdict.findings.extend(found)
        checkpoints |= cps
    prompt_md = [c for c in changes if c.path.startswith("prompts/") and c.path.endswith(".md")]
    if prompt_md and not _version_bump_ok(changes):
        verdict.reasons.append("prompt edits must bump prompts/VERSION by exactly one")
    verdict.reasons += [f"protected core: {p}" for p in verdict.protected]
    verdict.reasons += [f"not allowlisted: {p}" for p in verdict.not_allowlisted]
    verdict.reasons += [f"{f.path}: {f.rule}: {f.line}" for f in verdict.findings]
    if not changes:
        verdict.reasons.append("no changed files")
    if not selfdev:
        verdict.reasons.append(f"branch {branch!r} is not a {BRANCH_PREFIX} branch; human review only")
    verdict.checkpoints = sorted(checkpoints)
    verdict.eligible = not verdict.reasons
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--branch", required=True, help="the PR head branch name")
    args = parser.parse_args()
    verdict = evaluate(parse_unified_diff(sys.stdin.read()), args.branch)
    print(json.dumps(verdict.model_dump(), indent=1))
    # A human PR is not this gate's business; a selfdev PR that is not eligible fails the check.
    sys.exit(1 if verdict.selfdev and not verdict.eligible else 0)


if __name__ == "__main__":
    main()
