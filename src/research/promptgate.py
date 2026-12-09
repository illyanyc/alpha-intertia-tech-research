"""Path allowlist for bot prompt PRs, run by CI from ``main``.

A PR is eligible for the prompt gate only if every changed file is ``prompts/*.md`` (never
``prompts/HEADER.md`` or the citation checker's ``prompts/citation.md``, a gate input),
``prompts/VERSION``, or ``reviews/*.json``. Anything else (workflows, the
model client, spend, sandbox, evals, prompting, epoch, pyproject) makes it ineligible: a human
reviews it like any other code change. Auto-merge is off in phase one either way.

    python -m research.promptgate --base-version 1 --head-version 2 < changed-files.txt
"""

from __future__ import annotations

import argparse
import json
import re
import sys

ALLOWED = (
    re.compile(r"^prompts/(?!(HEADER|citation)\.md$)[A-Za-z0-9_\-]+\.md$"),
    re.compile(r"^prompts/VERSION$"),
    re.compile(r"^reviews/[A-Za-z0-9_\-:.]+\.json$"),
)


def offending_paths(paths: list[str]) -> list[str]:
    return [p for p in paths if not any(rx.match(p) for rx in ALLOWED)]


def check(paths: list[str], base_version: int | None, head_version: int | None) -> tuple[bool, list[str]]:
    reasons = [f"not allowlisted: {p}" for p in offending_paths(paths)]
    touches_prompts = any(p.startswith("prompts/") and p.endswith(".md") for p in paths)
    if touches_prompts and (base_version is None or head_version != base_version + 1):
        reasons.append(f"prompts/VERSION must be bumped by one ({base_version} -> {head_version})")
    if not paths:
        reasons.append("no changed files")
    return not reasons, reasons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-version", type=int, default=None)
    parser.add_argument("--head-version", type=int, default=None)
    args = parser.parse_args()
    paths = [line.strip() for line in sys.stdin if line.strip()]
    ok, reasons = check(paths, args.base_version, args.head_version)
    print(json.dumps({"eligible": ok, "reasons": reasons}))


if __name__ == "__main__":
    main()
