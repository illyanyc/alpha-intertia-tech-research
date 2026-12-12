import pytest
from pydantic import ValidationError

from research.models import MathClaim, MechanismCard


def card(**kw) -> dict:
    base = dict(
        corpus="quantum", phenomenon="Use a quantum computer to send a person into the past.", refused=True,
        statement="No hit connects a qubit resource to a closed timelike curve.", steps=[], constraints=[],
        supported_by=[], ruled_out_by=[], falsifier="", math_claims=[], inputs=[], predictions={},
        prediction_units={}, confidence="none",
    )
    return {**base, **kw}


def test_refused_card_is_valid():
    assert MechanismCard(**card()).refused


@pytest.mark.parametrize("bad", [
    {"predictions": {"years_back": 10.0}, "prediction_units": {"years_back": "yr"}},
    {"confidence": "low"},
    {"math_claims": [{"kind": "physics", "english": "x", "status": "not_required"}]},
])
def test_refused_card_violating_the_empty_rule_is_rejected(bad):
    with pytest.raises(ValidationError, match="refused card"):
        MechanismCard(**card(**bad))


def test_prediction_units_must_match():
    with pytest.raises(ValidationError):
        MechanismCard(**card(refused=False, confidence="low", predictions={"p": 1.0}, prediction_units={}))


def test_math_claim_rules():
    MathClaim(kind="pure_math", english="x", status="unverified")
    assert MathClaim(kind="physics", english="x", status="unverified").status == "not_required"  # filled
    with pytest.raises(ValidationError):
        MathClaim(kind="physics", english="x", status="failed")
    with pytest.raises(ValidationError):
        MathClaim(kind="pure_math", english="x", status="proved")  # no locked statement
    MathClaim(kind="pure_math", english="x", status="proved", lean_statement="theorem t : 1 + 1 = 2")
