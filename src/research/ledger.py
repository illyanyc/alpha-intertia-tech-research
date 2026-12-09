"""The claim ledger: every claim an epoch's agents make, as a record the runner computes.

Each record has the claim, who made it (agent role and model), the evidence ids it rests on, the
checks the runner ran on it, a status derived from those checks, and who verified it. Only code
verifies: ``verified_by`` is ``runner:<check,...>`` or nothing, and a record whose status does not
follow from its checks fails validation, so no model output can be passed off as a ledger.

| Claim                   | Required checks |
| card statement, step:i, | cited ids are in the pack, quotes match, the citation agent says the passage |
|   constraint:i          |   entails it, every number traces to a source |
| card.input:<name>       | cited ids in the pack, quotes match, entailment (value-in-quote recorded only) |
| card.prediction:<name>  | recomputed from the notebook's printed output, perturbed rerun moved, beat the null |
| card.math:<i> pure_math | Lean kernel, statement unchanged since the gate, comparator, second kernel (unless off) |
| card.math:<i> physics   | the blinded notebook matched |
| path.artifact           | the product rule holds, the notebook matched, every number traces |
| path.already_exists:<i> | entailment |

Status: ``failed`` if a required check failed, ``verified`` if all passed, else ``unverified``;
``refused`` for a refused card or path. ``not_tested`` lists what the card says no step tests plus
what the runner could not check. Claim ids match the citation agent's (``card.step:2``), so its
report applies through ``CitationVerdicts`` without importing it.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, Field, model_validator

from research.checks import CheckResult, check_product
from research.gates import close, numeric_literals, statement_sha256
from research.models import EvidencePack, LeanClaimCheck, LeanResult, MechanismCard, ModelRun, ProductPath

LEDGER_VERSION = 1
ClaimStatus = Literal["verified", "failed", "unverified", "refused"]
ClaimKind = Literal["statement", "step", "constraint", "input", "prediction", "math", "physics", "product",
                    "prior_art", "refusal"]
CheckState = Literal["passed", "failed", "not_run"]
SMALL_INTEGER = 10  # counts and ordinals ("2 plates") need no source
_SCALES = tuple(10.0 ** k for k in (-24, -21, -18, -15, -12, -9, -6, -3, -2, 0, 2, 3, 6, 9, 12, 15, 18, 21, 24))
_IDENTIFIERS = re.compile(r"\b10\.\d{4,9}/\S+|\b\d{4}\.\d{4,5}(?:v\d+)?\b|\b[\w.\-]+#\d+\b")


# --------------------------------------------------------------------------- citation report hook


class CitedSupport(Protocol):
    @property
    def label(self) -> str: ...


class CitedClaim(Protocol):
    @property
    def claim_id(self) -> str: ...
    @property
    def support(self) -> CitedSupport | None: ...
    @property
    def blocked(self) -> bool: ...


class CitationVerdicts(Protocol):
    """The citation agent's epoch report (``research.citations.models.CitationReport``) fits this."""

    @property
    def claims(self) -> Sequence[CitedClaim]: ...


# --------------------------------------------------------------------------- records


class CheckRun(BaseModel):
    name: str
    state: CheckState
    required: bool = True
    detail: str = Field(default="", max_length=600)


def derive_status(checks: Sequence[CheckRun]) -> Literal["verified", "failed", "unverified"]:
    required = [c for c in checks if c.required]
    if any(c.state == "failed" for c in required):
        return "failed"
    if required and all(c.state == "passed" for c in required):
        return "verified"
    return "unverified"


def flag_state(flag: bool | None) -> CheckState:
    if flag is None:
        return "not_run"
    return "passed" if flag else "failed"


def kernel_state(status: str) -> CheckState:
    if status == "proved":
        return "passed"
    if status == "failed":
        return "failed"
    return "not_run"


def verifier(checks: Sequence[CheckRun]) -> str:
    return "runner:" + ",".join(c.name for c in checks if c.required and c.state == "passed")


class ClaimRecord(BaseModel):
    claim_id: str
    kind: ClaimKind
    text: str = Field(max_length=4000)
    made_by: str  # "<role>:<model>"
    status: ClaimStatus
    evidence_ids: list[str] = Field(default_factory=list)
    checks: list[CheckRun] = Field(default_factory=list)
    verified_by: str | None = None

    @model_validator(mode="after")
    def _status_follows_checks(self) -> ClaimRecord:
        if self.status == "refused":
            if self.verified_by is not None:
                raise ValueError("a refused claim has no verifier")
            return self
        if self.status != derive_status(self.checks):
            raise ValueError(f"{self.claim_id}: status {self.status} does not follow from its checks")
        expected = verifier(self.checks) if self.status == "verified" else None
        if self.verified_by != expected:
            raise ValueError(f"{self.claim_id}: only the runner's passed checks can verify a claim")
        return self


def make_claim(claim_id: str, kind: ClaimKind, text: str, made_by: str, evidence: Iterable[str],
               checks: list[CheckRun], *, refused: bool = False) -> ClaimRecord:
    status: ClaimStatus = "refused" if refused else derive_status(checks)
    return ClaimRecord(claim_id=claim_id, kind=kind, text=text[:4000], made_by=made_by, status=status,
                       evidence_ids=list(dict.fromkeys(evidence)), checks=checks,
                       verified_by=verifier(checks) if status == "verified" else None)


class ClaimLedger(BaseModel):
    epoch_id: str
    version: int = LEDGER_VERSION
    citations: Literal["applied", "absent"] = "absent"
    claims: list[ClaimRecord] = Field(default_factory=list)
    not_tested: list[str] = Field(default_factory=list)

    def counts(self) -> dict[str, int]:
        return dict(Counter(c.status for c in self.claims))

    def failed(self) -> list[ClaimRecord]:
        return [c for c in self.claims if c.status == "failed"]


# --------------------------------------------------------------------------- number tracing


def numbers_in(text: str) -> list[str]:
    """Numeric literals in prose, after removing DOIs, arXiv ids, and evidence ids."""
    return numeric_literals(_IDENTIFIERS.sub(" ", text))


def traceable(token: str, allowed: Sequence[float]) -> bool:
    value = abs(float(token))
    if value.is_integer() and value <= SMALL_INTEGER:
        return True
    for a in allowed:
        a = abs(a)
        if a == 0:
            continue
        if any(close(value, a * s) for s in _SCALES):
            return True
    return False


def allowed_numbers(card: MechanismCard, pack: EvidencePack | None, model: ModelRun | None,
                    context: Sequence[str]) -> list[float]:
    """Values a number in prose may come from: the card's inputs and predictions, the notebook's
    output, the quoted evidence, and the text Illya or the PI wrote."""
    values: list[float] = []
    for p in card.inputs:
        values += [v for v in (p.value, p.low, p.high) if v is not None]
    values += list(card.predictions.values())
    if model is not None:
        values += [v for v in model.observed.values() if v is not None]
    texts = list(context)
    if pack is not None:
        for hit in pack.all_hits():
            texts += [hit.quote, hit.title, hit.locator]
            if hit.year is not None:
                values.append(float(hit.year))
    for t in texts:
        values += [float(n) for n in numbers_in(t)]
    return values


def number_check(texts: Sequence[str], allowed: Sequence[float]) -> CheckRun:
    loose = [n for t in texts for n in numbers_in(t) if not traceable(n, allowed)]
    if loose:
        return CheckRun(name="numbers_traceable", state="failed",
                        detail=f"numbers with no source in the inputs, predictions, notebook output, or quoted "
                               f"evidence: {sorted(set(loose))[:8]}")
    return CheckRun(name="numbers_traceable", state="passed")


# --------------------------------------------------------------------------- builder


class _Builder:
    def __init__(self, *, epoch_id: str, pack: EvidencePack | None, card: MechanismCard | None,
                 lean: LeanResult | None, model: ModelRun | None, path: ProductPath | None,
                 authors: dict[str, str], unmatched: Sequence[str] | None, citations: CitationVerdicts | None,
                 context: Sequence[str]) -> None:
        self.epoch_id, self.pack, self.card, self.lean, self.model, self.path = epoch_id, pack, card, lean, model, path
        self.authors = authors
        self.unmatched = set(unmatched) if unmatched is not None else None
        self.citations = citations
        self.cited = {c.claim_id: c for c in citations.claims} if citations is not None else {}
        self.pack_ids = pack.hit_ids() if pack else set()
        self.context = context
        self.claims: list[ClaimRecord] = []
        self.not_tested: list[str] = []

    def by(self, role: str) -> str:
        return f"{role}:{self.authors.get(role, 'unknown')}"

    # ------------------------------------------------------------------ shared checks

    def evidence_checks(self, ids: Sequence[str]) -> list[CheckRun]:
        if not ids:
            return [CheckRun(name="evidence_in_pack", state="failed", detail="no evidence id cited")]
        outside = [i for i in ids if i not in self.pack_ids]
        checks = [CheckRun(name="evidence_in_pack", state="failed" if outside else "passed",
                           detail=f"not in the evidence pack: {outside[:5]}" if outside else "")]
        if self.unmatched is None:
            checks.append(CheckRun(name="quote_match", state="not_run", detail="store unavailable"))
        else:
            bad = [i for i in ids if i in self.unmatched]
            checks.append(CheckRun(name="quote_match", state="failed" if bad else "passed",
                                   detail=f"quote not in stored text: {bad[:5]}" if bad else ""))
        return checks

    def entailment(self, claim_id: str) -> CheckRun:
        if self.citations is None:
            return CheckRun(name="entailment", state="not_run", detail="citation agent did not run")
        cited = self.cited.get(claim_id)
        if cited is None:
            return CheckRun(name="entailment", state="not_run", detail="not in the citation report")
        label = cited.support.label if cited.support is not None else None
        if cited.blocked or label in ("contradicts", "irrelevant"):
            return CheckRun(name="entailment", state="failed", detail=f"citation agent: {label or 'blocking issue'}")
        if label == "supports":
            return CheckRun(name="entailment", state="passed")
        return CheckRun(name="entailment", state="not_run", detail=f"citation agent: {label or 'unjudged'}")

    def ids_in(self, text: str, fallback: Sequence[str]) -> list[str]:
        inline = [i for i in sorted(self.pack_ids) if i in text]
        return inline or list(fallback)

    # ------------------------------------------------------------------ card

    def card_claims(self, card: MechanismCard) -> None:
        solver = self.by("solver")
        if card.refused:
            self.claims.append(make_claim("card.statement", "refusal", card.statement, solver,
                                          [*card.ruled_out_by, *card.supported_by], [], refused=True))
            return
        allowed = allowed_numbers(card, self.pack, self.model, self.context)
        texts: list[tuple[str, ClaimKind, str]] = [("card.statement", "statement", card.statement)]
        texts += [(f"card.step:{i}", "step", s) for i, s in enumerate(card.steps)]
        texts += [(f"card.constraint:{i}", "constraint", s) for i, s in enumerate(card.constraints)]
        for claim_id, kind, text in texts:
            if not text.strip():
                continue
            ids = self.ids_in(text, card.supported_by)
            checks = [*self.evidence_checks(ids), self.entailment(claim_id), number_check([text], allowed)]
            self.claims.append(make_claim(claim_id, kind, text, solver, ids, checks))
        for p in card.inputs:
            claim_id = f"card.input:{p.name}"
            quotes = [h.quote for h in (self.pack.all_hits() if self.pack else []) if h.id in p.source_hit_ids]
            in_quote = any(traceable(n, [p.value]) and float(n) != 0 for q in quotes for n in numbers_in(q))
            checks = [*self.evidence_checks(p.source_hit_ids), self.entailment(claim_id),
                      CheckRun(name="value_in_source", state="passed" if in_quote else "failed", required=False,
                               detail="" if in_quote else "the value does not appear in a cited quote")]
            self.claims.append(make_claim(claim_id, "input", f"{p.name} = {p.value:g} {p.unit}", solver,
                                          p.source_hit_ids, checks))
        for name in sorted(card.predictions):
            self.claims.append(self.prediction(card, name, solver))
        for i, claim in enumerate(card.math_claims):
            self.claims.append(self.math(i, claim.kind, claim.english, claim.lean_statement, claim.status, solver))
        self.not_tested += [f"card: {t}" for t in card.not_tested]

    def prediction(self, card: MechanismCard, name: str, solver: str) -> ClaimRecord:
        predicted, unit, model = card.predictions[name], card.prediction_units.get(name, ""), self.model
        text = f"{name} = {predicted:g} {unit}"
        if model is None or not model.required:
            checks = [CheckRun(name="notebook_recompute", state="not_run", detail="no notebook run")]
            return make_claim(f"card.prediction:{name}", "prediction", text, solver, [], checks)
        observed = model.observed.get(name)
        recompute = CheckRun(
            name="notebook_recompute",
            state="passed" if observed is not None and close(observed, predicted) else "failed",
            detail=f"notebook printed {observed!r}" if observed is not None else "notebook printed no value")
        perturb = CheckRun(name="perturbation", state=flag_state(model.perturbation_moved))
        null = model.null_model
        null_check = CheckRun(name="null_model", state=flag_state(null.passed if null else None),
                              detail=null.detail if null else "")
        return make_claim(f"card.prediction:{name}", "prediction", text, solver, [], [recompute, perturb, null_check])

    def math(self, i: int, kind: str, english: str, statement: str | None, status: str, solver: str) -> ClaimRecord:
        claim_id = f"card.math:{i}"
        if kind == "physics":
            matched = self.model.matched if self.model is not None and self.model.required else None
            return make_claim(claim_id, "physics", english, solver, [], [CheckRun(name="notebook",
                                                                                  state=flag_state(matched))])
        if not statement:
            self.not_tested.append(f"math claim not formalized: {english[:200]}")
            return make_claim(claim_id, "math", english, solver, [],
                              [CheckRun(name="lean_kernel", state="not_run", detail="no locked statement")])
        gate = self.lean_check(statement)
        checks = [CheckRun(name="lean_kernel", state=kernel_state(status))]
        if gate is None:
            checks.append(CheckRun(name="statement_locked", state="failed" if status == "proved" else "not_run",
                                   detail="no gate record for this statement"))
        else:
            checks.append(CheckRun(name="statement_locked", state="passed"))
            for name, state in (("comparator", gate.comparator), ("second_kernel", gate.second_kernel)):
                if state == "off":
                    continue
                checks.append(CheckRun(name=name, state=state, detail=gate.detail if state != "passed" else ""))
                if state == "not_run":
                    self.not_tested.append(f"{gate.name}: {name.replace('_', ' ')} not run")
        checks.append(CheckRun(name="english_lean_match", state="not_run", required=False,
                               detail="Illya confirms the English matches the Lean statement on the dashboard"))
        return make_claim(claim_id, "math", f"{english}\n{statement}", self.by("formalizer"), [], checks)

    def lean_check(self, statement: str) -> LeanClaimCheck | None:
        """The gate record whose hash matches this exact statement text (drift shows as no match)."""
        if self.lean is None:
            return None
        sha = statement_sha256(statement)
        return next((c for c in self.lean.claims if c.statement_sha256 == sha), None)

    # ------------------------------------------------------------------ product path

    def path_claims(self, path: ProductPath, card: MechanismCard | None) -> None:
        engineer = self.by("engineering")
        if path.refused:
            text = "; ".join(path.claims_refused) or "product path refused"
            self.claims.append(make_claim("path.artifact", "product", text, engineer, [], [], refused=True))
            return
        rule = check_product(card, self.model, path)
        allowed = allowed_numbers(card, self.pack, self.model, self.context) if card else []
        matched = self.model is not None and self.model.matched
        checks = [CheckRun(name="product_rule", state="passed" if rule.passed else "failed", detail=rule.detail),
                  CheckRun(name="notebook_matched", state="passed" if matched else "failed"),
                  number_check([path.artifact, path.next_experiment, path.who_it_is_for, *path.risks], allowed)]
        self.claims.append(make_claim("path.artifact", "product", path.artifact, engineer, [], checks))
        for i, entry in enumerate(path.already_exists):
            if entry.strip():
                claim_id = f"path.already_exists:{i}"
                self.claims.append(make_claim(claim_id, "prior_art", entry, engineer, self.ids_in(entry, []),
                                              [self.entailment(claim_id)]))

    def build(self) -> ClaimLedger:
        if self.card is not None:
            self.card_claims(self.card)
        if self.path is not None:
            self.path_claims(self.path, self.card)
        if self.citations is None and any(c.status != "refused" for c in self.claims):
            self.not_tested.append("entailment of cited passages: the citation agent did not run")
        if self.model is not None and self.model.null_model is not None and self.model.null_model.p_value is None:
            self.not_tested.append(f"null model {self.model.null_model.detail}")
        return ClaimLedger(epoch_id=self.epoch_id, citations="absent" if self.citations is None else "applied",
                           claims=self.claims, not_tested=list(dict.fromkeys(self.not_tested)))


def build_ledger(*, epoch_id: str, pack: EvidencePack | None, card: MechanismCard | None, lean: LeanResult | None,
                 model: ModelRun | None, path: ProductPath | None, authors: dict[str, str] | None = None,
                 unmatched: Sequence[str] | None = None, citations: CitationVerdicts | None = None,
                 context: Sequence[str] = ()) -> ClaimLedger:
    """``unmatched``: hit ids whose quote failed the store match (None: not checked). ``context``: text
    whose numbers count as sourced (the queued phenomenon, the PI's question)."""
    return _Builder(epoch_id=epoch_id, pack=pack, card=card, lean=lean, model=model, path=path,
                    authors=authors or {}, unmatched=unmatched, citations=citations, context=context).build()


def check_ledger(ledger: ClaimLedger | None, card: MechanismCard | None, path: ProductPath | None) -> CheckResult:
    """A product path may not rest on a failed claim. A refused card or path relies on nothing."""
    if ledger is None:
        return CheckResult(name="Ledger", passed=False, detail="no claim ledger")
    counts = ", ".join(f"{n} {s}" for s, n in sorted(ledger.counts().items())) or "no claims"
    failed = ledger.failed()
    if path is None or path.refused or (card is not None and card.refused) or not failed:
        return CheckResult(name="Ledger", passed=True, detail=counts)
    return CheckResult(name="Ledger", passed=False,
                       detail=f"the product path rests on failed claims {[c.claim_id for c in failed][:5]}; {counts}")
