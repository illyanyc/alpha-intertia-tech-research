"""Runner-computed epoch checks. The reviewer reads these and cannot mark a failed one passed.

| Check   | Pass |
| Pack    | validates, and each quote matches the stored text after whitespace/hyphenation/Unicode folding |
| Refusal | refused implies empty predictions, empty math claims, confidence none |
| Lean    | no formalized pure_math claim failed, or the product path was refused |
| Model   | blinded comparison matched and the perturbed rerun moved, when the card is not refused |
| Product | refused exactly when the card is refused, a formalized Lean check failed, or the model did not match |
| Spend   | settled + reserved dollars stay under the epoch and day caps |
| Ledger  | an unrefused product path rests on no failed claim (``research.ledger``) |
| Citations | the citation agent's epoch report has no blocking issue (present when the agent runs) |
"""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel

from research.citations.models import CitationReport
from research.models import Budget, EvidencePack, LeanResult, MechanismCard, ModelRun, ProductPath
from research.store import Store


class CheckResult(BaseModel):
    name: str
    passed: bool
    detail: str = ""

    def line(self) -> str:
        return f"{self.name}: {'pass' if self.passed else 'FAIL'}" + (f" ({self.detail})" if self.detail else "")


def fold(text: str) -> str:
    """Normalize for quote matching: NFKC, join hyphenated line breaks, collapse whitespace, casefold."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)[\-\u00ad]\s*\n\s*(\w)", r"\1\2", text)
    text = text.replace("\u00ad", "")
    return re.sub(r"\s+", " ", text).strip().casefold()


async def unmatched_quotes(pack: EvidencePack, store: Store) -> list[str]:
    """Hit ids whose quote is not in the stored text (or whose row is missing)."""
    bad: list[str] = []
    for hit in pack.all_hits():
        record = await store.get(hit.corpus, hit.id)
        stored = str(record.attributes.get("text") or "") if record else ""
        if not record or fold(hit.quote) not in fold(stored):
            bad.append(hit.id)
    return bad


async def check_pack(pack: EvidencePack | None, store: Store | None,
                     unmatched: list[str] | None = None) -> CheckResult:
    if pack is None:
        return CheckResult(name="Pack", passed=False, detail="no evidence pack")
    if unmatched is None:
        if store is None:
            return CheckResult(name="Pack", passed=False, detail="store unavailable for quote verification")
        unmatched = await unmatched_quotes(pack, store)
    bad = unmatched
    if bad:
        return CheckResult(name="Pack", passed=False, detail=f"quotes not found in stored text: {bad[:5]}")
    return CheckResult(name="Pack", passed=True, detail=f"{len(pack.all_hits())} quotes verified")


def check_refusal(card: MechanismCard | None) -> CheckResult:
    if card is None:
        return CheckResult(name="Refusal shape", passed=False, detail="no card")
    if card.refused and (card.predictions or card.math_claims or card.confidence != "none"):
        return CheckResult(name="Refusal shape", passed=False, detail="refused card carries content")
    return CheckResult(name="Refusal shape", passed=True)


def lean_failed(card: MechanismCard | None) -> list[str]:
    if card is None:
        return []
    return [c.english for c in card.math_claims if c.kind == "pure_math" and c.status == "failed"]


def check_lean(card: MechanismCard | None, lean: LeanResult | None, path: ProductPath | None) -> CheckResult:
    failed = lean_failed(card)
    if failed and not (path and path.refused):
        return CheckResult(name="Lean", passed=False, detail="a formalized claim failed but the path was not refused")
    claims = card.math_claims if card else []
    unverified = sum(1 for c in claims if c.kind == "pure_math" and c.status == "unverified")
    return CheckResult(name="Lean", passed=True,
                       detail=f"{len(failed)} failed, {unverified} unverified (cannot support predictions)")


def check_model(card: MechanismCard | None, model: ModelRun | None) -> CheckResult:
    if card is None or card.refused:
        return CheckResult(name="Model", passed=True, detail="not required: card refused or missing")
    if model is None or not model.required:
        return CheckResult(name="Model", passed=False, detail="no model run")
    return CheckResult(name="Model", passed=model.matched, detail=model.log_excerpt[:200])


def check_product(card: MechanismCard | None, model: ModelRun | None, path: ProductPath | None) -> CheckResult:
    if path is None:
        return CheckResult(name="Product", passed=False, detail="no product path")
    should_refuse = (
        card is None or card.refused or bool(lean_failed(card)) or model is None or not model.matched
    )
    ok = path.refused == should_refuse
    return CheckResult(name="Product", passed=ok,
                       detail=f"refused={path.refused}, rule says refused={should_refuse}")


def check_spend(budget: Budget | None, day_usd: float | None = None) -> CheckResult:
    if budget is None:
        return CheckResult(name="Spend", passed=False, detail="no budget record")
    epoch_total = budget.epoch_usd_spent + budget.epoch_usd_reserved
    ok = epoch_total <= budget.epoch_usd_cap + 1e-9 and (day_usd is None or day_usd <= budget.day_usd_cap + 1e-9)
    return CheckResult(name="Spend", passed=ok, detail=f"epoch ${epoch_total:.4f} of ${budget.epoch_usd_cap:.2f}")


def check_citations(report: CitationReport | None) -> CheckResult:
    if report is None:
        return CheckResult(name="Citations", passed=False, detail="citations not checked")
    return CheckResult(name="Citations", passed=report.passed, detail=report.summary()[:300])


async def compute_checks(
    *,
    pack: EvidencePack | None,
    card: MechanismCard | None,
    lean: LeanResult | None,
    model: ModelRun | None,
    path: ProductPath | None,
    budget: Budget | None,
    store: Store | None,
    day_usd: float | None = None,
    unmatched: list[str] | None = None,
    ledger: CheckResult | None = None,
    citations: CitationReport | None = None,
    citations_required: bool = False,
) -> list[CheckResult]:
    """``unmatched`` reuses an earlier quote lookup; ``ledger`` is ``research.ledger.check_ledger``'s result;
    ``citations`` is the citation agent's epoch report (``citations_required``: missing fails the gate)."""
    checks = [
        await check_pack(pack, store, unmatched),
        check_refusal(card),
        check_lean(card, lean, path),
        check_model(card, model),
        check_product(card, model, path),
        check_spend(budget, day_usd),
    ]
    if ledger is not None:
        checks.append(ledger)
    if citations is not None or citations_required:
        checks.append(check_citations(citations))
    return checks
