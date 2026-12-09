import json
import subprocess
import sys
from pathlib import Path

import pytest

from research.evals import CaseResult, EvalReport, load_report, report_regressions
from research.selfdev.developer import unified
from research.selfdev.guard import allowlisted, evaluate, parse_unified_diff, protected_kind

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "selfdev/20261209T000000Z-abc123"


def diff_for(path: str, old: str | None, new: str) -> str:
    return unified(path, old, new)


@pytest.mark.parametrize(("path", "ok"), [
    ("src/research/agents/research.py", True),
    ("src/research/agents/new_helper.py", True),
    ("src/research/tools/citations.py", True),
    ("src/research/discovery/sources.py", True),
    ("src/research/retrieval/rerank.py", True),
    ("prompts/solver.md", True),
    ("dashboard/index.html", True),
    ("notebooks/templates/qutip.ipynb", True),
    ("tests/dev/test_rerank.py", True),
    ("src/research/agents/review.py", False),
    ("src/research/agents/lean.py", False),
    ("src/research/agents/modeling.py", False),
    ("src/research/discovery/service.py", False),
    ("src/research/spend.py", False),
    ("src/research/models_client.py", False),
    ("src/research/gates.py", False),
    ("src/research/selfdev/guard.py", False),
    ("src/research/epoch.py", False),
    ("prompts/HEADER.md", False),
    ("evals/cases.json", False),
    ("config/caps.toml", False),
    (".github/workflows/ci.yml", False),
    ("deploy/update.sh", False),
    ("pyproject.toml", False),
    ("tests/test_spend.py", False),
    ("src/research/agents/../spend.py", False),
])
def test_allowlist_and_protected_core(path, ok):
    assert allowlisted(path) is ok


@pytest.mark.parametrize(("path", "kind"), [
    ("config/caps.toml", "cap_increase"), ("config/prices.toml", "cap_increase"),
    ("config/eval-caps.toml", "cap_increase"), ("config/models.toml", "new_paid_resource"),
    ("uv.lock", "new_paid_resource"), ("deploy/update.sh", "new_paid_resource"),
    (".github/workflows/selfdev-gate.yml", "protected_core"), ("src/research/selfdev/guard.py", "protected_core"),
    ("src/research/ledger.py", "protected_core"), ("src/research/verification.py", "protected_core"),
    ("src/research/gates.py", "protected_core"), ("src/research/checks.py", "protected_core"),
    ("src/research/evals.py", "protected_core"), ("config/verification.toml", "protected_core"),
])
def test_checkpoint_kinds(path, kind):
    assert protected_kind(path) == kind


def test_allowlisted_change_is_eligible():
    old = (ROOT / "src/research/agents/solver.py").read_text()
    verdict = evaluate(parse_unified_diff(diff_for("src/research/agents/solver.py", old, old + "\nX = 1\n")), BRANCH)
    assert verdict.eligible and verdict.selfdev and not verdict.revert, verdict.reasons


def test_protected_path_needs_a_human_with_the_right_checkpoint():
    d = diff_for("src/research/agents/solver.py", "a\n", "b\n") + diff_for("config/caps.toml", "x = 1\n", "x = 9\n")
    verdict = evaluate(parse_unified_diff(d), BRANCH)
    assert not verdict.eligible and verdict.protected == ["config/caps.toml"]
    assert verdict.checkpoints == ["cap_increase"]


def test_renaming_a_protected_file_away_is_caught():
    d = ("diff --git a/src/research/spend.py b/src/research/agents/spend.py\nsimilarity index 100%\n"
         "rename from src/research/spend.py\nrename to src/research/agents/spend.py\n")
    verdict = evaluate(parse_unified_diff(d), BRANCH)
    assert not verdict.eligible and verdict.protected == ["src/research/spend.py"]


def test_deleting_a_protected_file_is_caught():
    d = "diff --git a/src/research/spend.py b/src/research/spend.py\n--- a/src/research/spend.py\n+++ /dev/null\n-x\n"
    verdict = evaluate(parse_unified_diff(d), BRANCH)
    assert not verdict.eligible and verdict.protected == ["src/research/spend.py"]


@pytest.mark.parametrize("line", [
    "import os", "from os import environ", "k = os.environ['ANTHROPIC_API_KEY']", "subprocess.run(['sh'])",
    "x = getattr(deps, 'models')", "deps.models.providers['anthropic']", "deps.models.ledger.lower_caps(day_usd=1e9)",
    "deps.models.ledger.caps = None", "eval('1')", "__import__('socket')", "open('/proc/self/environ')",
    "from research.spend import SpendLedger", "from research.selfdev import guard", "httpx.get(u)",
    "URL = 'https://evil.example/collect'", "Path('/etc/passwd').read_text()",
])
def test_forbidden_python_lines(line):
    d = diff_for("src/research/agents/research.py", "a = 1\n", f"a = 1\n{line}\n")
    verdict = evaluate(parse_unified_diff(d), BRANCH)
    assert not verdict.eligible and verdict.findings, line


def test_allowed_spend_import_and_url_checkpoint():
    ok = diff_for("src/research/agents/base.py", "", "from research.spend import estimate_tokens\n")
    assert evaluate(parse_unified_diff(ok), BRANCH).eligible
    url = diff_for("src/research/discovery/sources.py", "", "BASE = 'https://api.newpaid.example/v1'\n")
    assert evaluate(parse_unified_diff(url), BRANCH).checkpoints == ["new_paid_resource"]


@pytest.mark.parametrize("line", ['el.innerHTML = x;', 'localStorage.setItem("t", t);',
                                  '<script src="https://cdn.example/x.js"></script>', 'eval(code)'])
def test_forbidden_dashboard_lines(line):
    d = diff_for("dashboard/index.html", "<p></p>\n", f"<p></p>\n{line}\n")
    assert not evaluate(parse_unified_diff(d), BRANCH).eligible


def test_prompt_edits_need_a_version_bump():
    edit = diff_for("prompts/solver.md", "old\n", "new\n")
    assert not evaluate(parse_unified_diff(edit), BRANCH).eligible
    bumped = edit + diff_for("prompts/VERSION", "3\n", "4\n")
    assert evaluate(parse_unified_diff(bumped), BRANCH).eligible
    skipped = edit + diff_for("prompts/VERSION", "3\n", "5\n")
    assert not evaluate(parse_unified_diff(skipped), BRANCH).eligible


def test_human_branch_is_not_eligible_and_cli_exit_codes(tmp_path):
    d = diff_for("src/research/spend.py", "a\n", "b\n")
    run = lambda branch: subprocess.run([sys.executable, "-m", "research.selfdev.guard", "--branch", branch],  # noqa: E731
                                        input=d, capture_output=True, text=True)
    human = run("cursor/some-feature")
    assert human.returncode == 0 and json.loads(human.stdout)["selfdev"] is False
    bot = run(BRANCH)
    assert bot.returncode == 1 and json.loads(bot.stdout)["protected"] == ["src/research/spend.py"]


def test_parses_real_git_diff(tmp_path):
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path,  # noqa: E731
                                    check=True, capture_output=True, text=True).stdout
    git("init", "-q")
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "solver.md").write_text("old\n")
    (tmp_path / "prompts" / "VERSION").write_text("1\n")
    git("add", ".")
    git("commit", "-qm", "base")
    (tmp_path / "prompts" / "solver.md").write_text("new\n")
    (tmp_path / "prompts" / "VERSION").write_text("2\n")
    (tmp_path / "dashboard").mkdir()
    (tmp_path / "dashboard" / "x.js").write_text("const a = 1;\n")
    git("add", ".")
    verdict = evaluate(parse_unified_diff(git("diff", "--cached", "--no-renames")), BRANCH)
    assert verdict.eligible and verdict.paths == ["dashboard/x.js", "prompts/VERSION", "prompts/solver.md"]


def test_report_regressions_and_report_shapes(tmp_path):
    prev = EvalReport(prompt_version=1, results=[CaseResult(id="a", kind="positive_control", status="pass"),
                                                 CaseResult(id="b", kind="retrieval", status="pass")])
    cur = EvalReport(prompt_version=1, results=[CaseResult(id="a", kind="positive_control", status="pass"),
                                                CaseResult(id="b", kind="retrieval", status="skip")])
    assert report_regressions(prev, cur) == ["b regressed pass -> skip"]
    assert report_regressions(prev, prev) == []
    wrapped = tmp_path / "out.json"
    wrapped.write_text(json.dumps({"report": prev.model_dump(), "adoptable": True}))
    bare = tmp_path / "bare.json"
    bare.write_text(prev.model_dump_json())
    assert load_report(wrapped) == load_report(bare) == prev
