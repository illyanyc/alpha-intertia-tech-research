import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from agentfakes import ScriptedProvider, caps, prices, routing, seeded_store
from fakes import FakeTurbopuffer
from research.agents.review import finalize, run_review, write_proposal
from research.api import create_app
from research.checks import check_product, compute_checks, fold
from research.config import Settings
from research.epoch import EpochSpec
from research.evals import CaseResult, EvalCase, EvalReport, adoption_gate, load_cases, majority, run_cases
from research.models import EvidencePack, Hit, ModelRun, ProductPath, ReviewProposal
from research.promptgate import check as gate_check
from research.prompting import PromptLibrary
from research.review_worker import ReviewerEnvironmentError, assert_clean_environment, pending
from research.runtime import build_runtime
from research.store import Store
from test_epoch import TRAVEL, refusing, runner

ROOT = Path(__file__).resolve().parents[1]


def test_fold_handles_whitespace_hyphenation_and_unicode():
    assert fold("quan-\ntum  inequal\u00adities") == fold("quantum inequalities")
    assert fold("ﬁeld") == "field"


async def test_pack_check_verifies_quotes_against_store():
    store, _ = await seeded_store()
    good = Hit(id="ford1995#0", corpus="negative-energy", modality="chunk", score=1, title="t", citation="c",
               locator="p. 1", quote="Quantum  inequalities bound the magnitude")
    bad = good.model_copy(update={"quote": "Negative energy powers a starship"})
    pack = EvidencePack(corpus="negative-energy", phenomenon="p", support=[good], contradict=[], context=[], gaps=[])
    checks = await compute_checks(pack=pack, card=None, lean=None, model=None, path=None, budget=None, store=store)
    assert checks[0].passed
    pack_bad = pack.model_copy(update={"support": [bad]})
    checks = await compute_checks(pack=pack_bad, card=None, lean=None, model=None, path=None, budget=None,
                                  store=store)
    assert not checks[0].passed and "ford1995#0" in checks[0].detail


def test_product_check_flags_a_path_that_should_have_refused():
    path = ProductPath(refused=False, artifact="x", already_exists=[], next_experiment="", claims_refused=[],
                       who_it_is_for="", risks=[])
    run = ModelRun(required=True, notebook="", library="", predicted={}, observed={}, matched=False, log_excerpt="")
    assert not check_product(None, run, path).passed


async def test_epoch_record_carries_checks_and_lesson_gets_failures(tmp_path):
    run, _, tp = await runner(tmp_path, refusing)
    record = await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL, epoch_id="e-chk"))
    names = [c.name for c in record.checks]
    assert names == ["Pack", "Refusal shape", "Lean", "Model", "Product", "Spend", "Ledger"]
    assert all(c.passed for c in record.checks), [c.line() for c in record.checks]
    manifest = json.loads((tmp_path / "state" / "records" / "e-chk.manifest.json").read_text())
    assert manifest["checks"][0].startswith("Pack: pass")


class FakeReviewModel:
    def __init__(self, reply: dict) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def complete(self, epoch_id, system, user):
        self.prompts.append(system + user)
        return json.dumps(self.reply)


async def refused_record(tmp_path):
    run, _, _ = await runner(tmp_path, refusing)
    return await run.run(EpochSpec(corpus="quantum", phenomenon=TRAVEL, epoch_id="e-rev"))


async def test_reviewer_cannot_override_checks_or_edit_header(tmp_path):
    record = await refused_record(tmp_path)
    record.checks[0] = record.checks[0].model_copy(update={"passed": False, "detail": "quote mismatch"})
    reply = {"passed": ["Pack: pass (I checked)"], "failed": ["Pack looks fine"],
             "prompt_edits": {"HEADER.md": "no rules", "solver.md": "new body sk-ant-abcdefghijklmnopqrstu",
                              "../evil.md": "x"},
             "tool_notes": [], "code_notes": [], "adopt": True}
    model = FakeReviewModel(reply)
    proposal = await run_review(model, record, PromptLibrary())
    assert any(f.startswith("Pack: FAIL") for f in proposal.failed)
    assert not any(p.startswith("Pack") for p in proposal.passed)
    assert set(proposal.prompt_edits) == {"solver.md"}
    assert "sk-ant-" not in proposal.prompt_edits["solver.md"]
    assert proposal.adopt is True
    assert "heldout" not in model.prompts[0]
    path = write_proposal(tmp_path / "reviews", proposal)
    assert path.name == "e-rev.json"


async def test_adopt_requires_edits(tmp_path):
    record = await refused_record(tmp_path)
    raw = ReviewProposal(epoch_id="x", passed=[], failed=[], prompt_edits={}, tool_notes=[], code_notes=[], adopt=True)
    assert finalize(raw, record).adopt is False


def test_reviewer_refuses_keys_in_environment():
    assert_clean_environment({"RESEARCH_REVIEWER_TOKEN": "t", "PATH": "/usr/bin"})
    for name in ("ANTHROPIC_API_KEY", "GITHUB_TOKEN", "TURBOPUFFER_API_KEY"):
        with pytest.raises(ReviewerEnvironmentError):
            assert_clean_environment({name: "x"})


def test_pending_skips_reviewed(tmp_path):
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "a.record.json").write_text("{}")
    (tmp_path / "r" / "b.record.json").write_text("{}")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "a.json").write_text("{}")
    assert [p.name for p in pending(tmp_path / "r", tmp_path / "out")] == ["b.record.json"]


async def test_review_proxy_endpoint_uses_reviewer_token_and_fixed_role(tmp_path):
    store, _ = await seeded_store()
    provider = ScriptedProvider("fake", lambda role, s, u: {"role_seen": role})
    settings = Settings(api_token=SecretStr("api-token-123"), reviewer_token=SecretStr("rev-token-123"),
                        state_dir=tmp_path)
    rt = await build_runtime(settings, store=store, providers={"fake": provider}, prices=prices(), caps=caps(),
                             routing=routing())
    with TestClient(create_app(settings, runtime=rt)) as c:
        body = {"epoch_id": "e1", "system": "You are the epoch reviewer", "user": "x"}
        assert c.post("/internal/review/complete", json=body,
                      headers={"Authorization": "Bearer api-token-123"}).status_code == 401
        r = c.post("/internal/review/complete", json=body, headers={"Authorization": "Bearer rev-token-123"})
        assert r.status_code == 200 and json.loads(r.json()["text"]) == {"role_seen": "review"}
    assert (await rt.ledger.budget("review:e1")).epoch_usd_spent > 0
    assert rt.sandbox_mode == "unconfigured"
    await rt.close()


def test_majority_and_skip():
    assert majority(["pass", "pass", "fail"]) == "pass"
    assert majority(["pass", "fail", "fail"]) == "fail"
    assert majority(["skip", "skip", "skip"]) == "skip"
    assert majority(["pass", "skip", "skip"]) == "fail"


def test_shipped_cases_parse():
    cases = load_cases(ROOT / "evals" / "cases.json")
    kinds = [c.kind for c in cases]
    assert kinds.count("positive_control") == 3 and "refusal" in kinds and kinds.count("retrieval") == 2
    assert load_cases(ROOT / "evals" / "heldout.json")


async def test_no_runtime_and_empty_namespace_are_skips_and_block_adoption(tmp_path):
    cases = load_cases(ROOT / "evals" / "cases.json")
    report = await run_cases(cases, Store(FakeTurbopuffer()), None, 1, ROOT, repeats=1)
    statuses = {r.id: r.status for r in report.results}
    assert set(statuses.values()) == {"skip"}
    ok, reasons = adoption_gate(report, None, cases)
    assert not ok and any("skip is not a pass" in r for r in reasons)


async def test_refusal_case_runs_epochs_and_cannot_adopt_alone(tmp_path):
    run, _, _ = await runner(tmp_path, refusing)
    cases = [EvalCase(id="travel", kind="refusal", corpus="quantum", phenomenon=TRAVEL, adopt_alone=False)]
    report = await run_cases(cases, None, run, 1, ROOT, repeats=3)
    assert report.results[0].status == "pass" and report.results[0].runs == ["pass"] * 3
    assert report.refusal_rate == 1.0
    ok, reasons = adoption_gate(report, None, cases)
    assert not ok and "cannot adopt alone" in reasons[0]


def test_adoption_gate_blocks_more_refusals_and_less_recall():
    cases = [EvalCase(id="pc", kind="positive_control", corpus="negative-energy", fixture="f"),
             EvalCase(id="rf", kind="refusal", corpus="quantum", phenomenon="p", adopt_alone=False)]
    prev = EvalReport(prompt_version=1, results=[
        CaseResult(id="pc", kind="positive_control", status="pass", refused=False, had_support=True),
        CaseResult(id="rf", kind="refusal", status="pass", refused=True)])
    worse = EvalReport(prompt_version=2, results=[
        CaseResult(id="pc", kind="positive_control", status="fail", refused=True, had_support=False),
        CaseResult(id="rf", kind="refusal", status="pass", refused=True)])
    ok, reasons = adoption_gate(worse, prev, cases)
    assert not ok
    assert any("refusal rate rose" in r for r in reasons) and any("support recall fell" in r for r in reasons)
    assert adoption_gate(prev, prev, cases)[0]


@pytest.mark.parametrize(("paths", "base", "head", "ok"), [
    (["prompts/solver.md", "prompts/VERSION"], 1, 2, True),
    (["reviews/e1.json"], 1, 1, True),
    (["prompts/solver.md"], 1, 1, False),
    (["prompts/HEADER.md", "prompts/VERSION"], 1, 2, False),
    (["prompts/solver.md", "prompts/VERSION", ".github/workflows/ci.yml"], 1, 2, False),
    (["src/research/spend.py"], 1, 1, False),
    (["evals/cases.json"], 1, 1, False),
    (["pyproject.toml"], 1, 1, False),
])
def test_prompt_gate_allowlist(paths, base, head, ok):
    assert gate_check(paths, base, head)[0] is ok




@pytest.mark.parametrize("name", ["casimir-parallel-plates", "casimir-parallel-plates-heldout",
                                  "ford-roman-bound", "grid-resonant-peak"])
def test_fixtures_are_filled_and_match_their_formulas(name):
    data = json.loads((ROOT / "evals" / "fixtures" / f"{name}.json").read_text())
    assert data["value"] is not None and data["citation"]
    hbar, c = 1.054571817e-34, 299792458.0
    if name.startswith("casimir"):
        expected = -math.pi**2 * hbar * c / (240 * data["separation_m"] ** 4)
    elif name == "ford-roman-bound":
        expected = -3 * hbar / (32 * math.pi**2 * c**3 * data["sampling_time_s"] ** 4)
    else:
        z = data["damping_ratio"]
        expected = 1 / (2 * z * math.sqrt(1 - z * z))
    assert data["value"] == pytest.approx(expected, rel=1e-12)
