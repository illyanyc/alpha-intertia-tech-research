import json

import pytest
from pydantic import BaseModel, ValidationError

from agentfakes import client, seeded_store
from research.epoch import EpochRunner, EpochSpec, LocalRecordSink
from research.evals import EvalCase, Fixture, judge_epoch
from research.gates import SandboxGates, statement_sha256
from research.ledger import (
    CheckRun,
    ClaimRecord,
    build_ledger,
    check_ledger,
    make_claim,
    numbers_in,
    traceable,
)
from research.models import (
    EvidencePack,
    Hit,
    InputParam,
    LeanClaimCheck,
    LeanResult,
    MathClaim,
    MechanismCard,
    ModelRun,
    NullModelResult,
    ProductPath,
)
from research.prompting import PromptLibrary
from test_epoch import CASIMIR, casimir
from test_gates import CASIMIR_CELLS, STATEMENT, CannedLean, modeling_reply
from test_sandbox import unsafe_client

QUOTE = "For plates 1 um apart the attractive pressure is about 1.3 mPa, from pi^2 hbar c / 240 a^4."


def hit(i: str, quote: str = QUOTE) -> Hit:
    return Hit(id=i, corpus="negative-energy", modality="chunk", score=1.0, title="Casimir 1948", year=1948,
               citation="doi:10.1000/x", locator="p. 3", quote=quote)


PACK = EvidencePack(corpus="negative-energy", phenomenon=CASIMIR, support=[hit("cas#1")],
                    contradict=[], context=[hit("cas#0", "Plates in vacuum.")], gaps=[])


def card(**kw) -> MechanismCard:
    base = dict(corpus="negative-energy", phenomenon=CASIMIR, refused=False,
                statement="Plates 1 um apart feel about 1.3 mPa of attraction (cas#1).",
                steps=["vacuum modes between the plates are restricted"], constraints=["ideal conductors"],
                supported_by=["cas#1"], ruled_out_by=[], falsifier="measure at 1 um",
                math_claims=[MathClaim(kind="pure_math", english="2+2=4", status="proved", lean_statement=STATEMENT)],
                inputs=[InputParam(name="a_m", unit="m", value=1e-6, source_hit_ids=["cas#1"])],
                predictions={"pressure_pa": -0.0013}, prediction_units={"pressure_pa": "Pa"}, confidence="low",
                not_tested=["temperature corrections"])
    return MechanismCard(**{**base, **kw})


def model_run(matched: bool = True, observed: float = -0.0013001) -> ModelRun:
    null = NullModelResult(runs=6, valid=6, reproduced=0, p_value=0.143, alpha=0.2, passed=matched, seed=1)
    return ModelRun(required=True, notebook="nb", library="numpy-scipy", predicted={"pressure_pa": -0.0013},
                    observed={"pressure_pa": observed}, matched=matched, log_excerpt="", perturbation_moved=True,
                    null_model=null)


def lean(statement: str = STATEMENT, comparator="passed", kernel2="passed") -> LeanResult:
    check = LeanClaimCheck(name="two_add_two", statement_sha256=statement_sha256(statement), challenge="",
                           kernel=True, comparator=comparator, second_kernel=kernel2)
    return LeanResult(required=True, files=[], ok=True, log_excerpt="", claims=[check])


def path(**kw) -> ProductPath:
    base = dict(refused=False, artifact="Casimir pressure test cell at 1 um", already_exists=[],
                next_experiment="measure pressure at 1 um", claims_refused=[], who_it_is_for="metrology labs",
                risks=["patch potentials"])
    return ProductPath(**{**base, **kw})


def ledger(**kw):
    args = dict(epoch_id="e1", pack=PACK, card=card(), lean=lean(), model=model_run(), path=path(),
                authors={"solver": "opus", "engineering": "kimi"}, unmatched=[])
    return build_ledger(**{**args, **kw})


def by_id(led):
    return {c.claim_id: c for c in led.claims}


# --------------------------------------------------------------------------- records


def test_a_record_cannot_claim_more_than_its_checks():
    failing = [CheckRun(name="quote_match", state="failed")]
    with pytest.raises(ValidationError, match="does not follow"):
        ClaimRecord(claim_id="c", kind="statement", text="t", made_by="solver:x", status="verified",
                    checks=failing, verified_by="runner:quote_match")
    passing = [CheckRun(name="quote_match", state="passed")]
    with pytest.raises(ValidationError, match="only the runner"):
        ClaimRecord(claim_id="c", kind="statement", text="t", made_by="solver:x", status="verified",
                    checks=passing, verified_by="validator_card:kimi")
    with pytest.raises(ValidationError, match="does not follow"):  # no required check is not verification
        ClaimRecord(claim_id="c", kind="statement", text="t", made_by="solver:x", status="verified",
                    checks=[CheckRun(name="x", state="passed", required=False)], verified_by="runner:")
    ok = make_claim("c", "statement", "t", "solver:x", ["a", "a"], passing)
    assert ok.status == "verified" and ok.verified_by == "runner:quote_match" and ok.evidence_ids == ["a"]
    assert make_claim("c", "statement", "t", "s", [], [CheckRun(name="e", state="not_run")]).status == "unverified"


def test_number_tracing():
    allowed = [1e-6, -0.0013, 3.0]
    assert traceable("1", allowed) and traceable("1.3", allowed)  # 1 um, 1.3 mPa (SI prefixes)
    assert traceable("1.30", allowed) and traceable("1300", allowed)  # 1300 uPa
    assert not traceable("42", allowed) and not traceable("13", allowed)
    assert traceable("7", []) and not traceable("11", [])  # small counts need no source
    assert numbers_in("see cas#12 and doi 10.1103/PhysRev.73.360, arXiv 2401.01234v2: 42 kW") == ["42"]


# --------------------------------------------------------------------------- building


def test_matched_epoch_ledger_without_citation_agent():
    led = ledger()
    claims = by_id(led)
    assert claims["card.prediction:pressure_pa"].status == "verified"
    assert claims["card.prediction:pressure_pa"].verified_by == "runner:notebook_recompute,perturbation,null_model"
    assert claims["card.math:0"].status == "verified" and claims["card.math:0"].made_by == "formalizer:unknown"
    assert claims["path.artifact"].status == "verified" and claims["path.artifact"].made_by == "engineering:kimi"
    statement = claims["card.statement"]
    assert statement.status == "unverified" and statement.evidence_ids == ["cas#1"]
    assert statement.made_by == "solver:opus"
    assert {c.name: c.state for c in statement.checks}["entailment"] == "not_run"
    assert claims["card.input:a_m"].status == "unverified"  # entailment pending; value_in_source is not required
    assert led.citations == "absent" and "card: temperature corrections" in led.not_tested
    assert any("citation agent did not run" in t for t in led.not_tested)
    assert check_ledger(led, card(), path()).passed


class Support(BaseModel):
    label: str


class Cited(BaseModel):
    claim_id: str
    support: Support | None = None
    issues: list[str] = []

    @property
    def blocked(self) -> bool:
        return bool(self.issues)


class Report(BaseModel):
    claims: list[Cited]


def test_citation_report_applies_by_claim_id():
    report = Report(claims=[Cited(claim_id="card.statement", support=Support(label="supports")),
                            Cited(claim_id="card.step:0", support=Support(label="partial")),
                            Cited(claim_id="card.constraint:0", support=Support(label="contradicts")),
                            Cited(claim_id="card.input:a_m", support=Support(label="supports"), issues=["x"])])
    led = ledger(citations=report)
    claims = by_id(led)
    assert led.citations == "applied"
    assert claims["card.statement"].status == "verified"
    assert claims["card.step:0"].status == "unverified"
    assert claims["card.constraint:0"].status == "failed" and claims["card.input:a_m"].status == "failed"
    result = check_ledger(led, card(), path())
    assert not result.passed and "card.constraint:0" in result.detail
    assert check_ledger(led, card(), path(refused=True, artifact="", claims_refused=["x"])).passed


def test_fabricated_number_in_the_path_fails_its_claim():
    led = ledger(path=path(artifact="Casimir battery delivering 42 kW per plate"))
    artifact = by_id(led)["path.artifact"]
    assert artifact.status == "failed" and "42" in artifact.checks[-1].detail
    assert not check_ledger(led, card(), path()).passed


def test_uncited_or_outside_evidence_fails():
    led = ledger(card=card(statement="Plates attract.", supported_by=["elsewhere#9"]))
    checks = {c.name: c for c in by_id(led)["card.statement"].checks}
    assert checks["evidence_in_pack"].state == "failed" and "elsewhere#9" in checks["evidence_in_pack"].detail
    led = ledger(unmatched=["cas#1"])
    assert by_id(led)["card.statement"].status == "failed"
    assert by_id(ledger(unmatched=None))["card.statement"].checks[1].state == "not_run"


def test_lean_statement_drift_and_fidelity():
    drifted = card(math_claims=[MathClaim(kind="pure_math", english="2+2=4", status="proved",
                                          lean_statement="theorem two_add_two : (2 : ℕ) + 2 = 4 ∨ True")])
    claim = by_id(ledger(card=drifted))["card.math:0"]
    assert claim.status == "failed" and claim.checks[1].name == "statement_locked"
    claim = by_id(ledger(lean=lean(comparator="not_run", kernel2="off")))["card.math:0"]
    assert claim.status == "unverified" and [c.name for c in claim.checks] == \
        ["lean_kernel", "statement_locked", "comparator", "english_lean_match"]
    assert by_id(ledger(lean=lean(kernel2="failed")))["card.math:0"].status == "failed"
    unformalized = card(math_claims=[MathClaim(kind="pure_math", english="zeta(-3)=1/120", status="unverified")])
    led = ledger(card=unformalized)
    assert by_id(led)["card.math:0"].status == "unverified"
    assert any("not formalized" in t for t in led.not_tested)


def test_model_mismatch_and_refusals():
    led = ledger(model=model_run(matched=False, observed=-0.002))
    pred = by_id(led)["card.prediction:pressure_pa"]
    assert pred.status == "failed" and {c.name: c.state for c in pred.checks}["null_model"] == "failed"
    refused_path = path(refused=True, artifact="", claims_refused=["model did not match"])
    led = ledger(model=model_run(matched=False, observed=-0.002), path=refused_path)
    assert by_id(led)["path.artifact"].status == "refused" and check_ledger(led, card(), refused_path).passed
    refused_card = card(refused=True, predictions={}, prediction_units={}, math_claims=[], confidence="none",
                        ruled_out_by=["cas#0"])
    led = ledger(card=refused_card, model=None, lean=None, path=refused_path)
    assert [c.status for c in led.claims] == ["refused", "refused"]
    assert not check_ledger(None, card(), path()).passed


# --------------------------------------------------------------------------- through the epoch


def epoch_respond(artifact: str):
    def respond(role, system, user):
        if role in ("lean", "modeling"):
            return modeling_reply(CASIMIR_CELLS)(role, system, user)
        if role == "engineering":
            return {"refused": False, "artifact": artifact, "already_exists": [],
                    "next_experiment": "measure pressure at 1 um", "claims_refused": ["bulk power"],
                    "who_it_is_for": "metrology labs", "risks": ["patch potentials"]}
        reply = casimir(role, system, user)
        if role == "formalizer":
            reply = {"claims": [{"index": 0, "lean_statement": STATEMENT}]}
        return reply
    return respond


async def run_epoch(tmp_path, artifact: str):
    store, _ = await seeded_store()
    models, _ = await client(tmp_path, epoch_respond(artifact))
    sandbox = CannedLean(unsafe_client(tmp_path), "'two_add_two' depends on axioms: [propext]")
    run = EpochRunner(store=store, models=models, prompts=PromptLibrary(), sink=LocalRecordSink(tmp_path / "state"),
                      scratch_root=tmp_path / "scratch", gates=SandboxGates(sandbox, tmp_path / "nb"))
    return await run.run(EpochSpec(corpus="negative-energy", phenomenon=CASIMIR, epoch_id="e-led"))


async def test_epoch_records_the_ledger_and_manifest(tmp_path):
    record = await run_epoch(tmp_path, "Casimir pressure test cell at 1 um")
    assert record.outcome == "matched" and record.ledger is not None
    assert record.checks[-1].name == "Ledger" and record.checks[-1].passed
    manifest = json.loads((tmp_path / "state" / "records" / "e-led.manifest.json").read_text())
    assert manifest["ledger_sha256"] and manifest["claim_status"]["verified"] >= 2
    fixture = Fixture(phenomenon=CASIMIR, prediction_key="pressure_pa", unit="Pa", value=-0.0013)
    case = EvalCase(id="pc", kind="positive_control", corpus="negative-energy", fixture="f")
    assert judge_epoch(case, record, fixture)[0] == "pass"


async def test_fabricated_number_blocks_a_matched_epoch(tmp_path):
    record = await run_epoch(tmp_path, "Casimir cell that powers a 42 kW load")
    assert record.model.matched and not record.path.refused
    assert record.outcome == "blocked"
    ledger_check = record.checks[-1]
    assert ledger_check.name == "Ledger" and not ledger_check.passed and "path.artifact" in ledger_check.detail
    fixture = Fixture(phenomenon=CASIMIR, prediction_key="pressure_pa", unit="Pa", value=-0.0013)
    case = EvalCase(id="pc", kind="positive_control", corpus="negative-energy", fixture="f")
    status, detail = judge_epoch(case, record, fixture)
    assert status == "fail" and "ledger=FAIL" in detail
