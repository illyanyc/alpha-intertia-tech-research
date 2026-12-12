"""Math-claim status labels that a kind fixes are filled, not failed (epoch 20261212T000438Z-f25c8d: three
solver replies rejected for "physics ... unverified" and "pure_math ... not_required", $8.10 spent)."""

import pytest
from pydantic import ValidationError

from research.models import MathClaim


def test_the_only_valid_status_is_filled_for_each_kind():
    assert MathClaim(kind="physics", english="e", status="unverified").status == "not_required"
    assert MathClaim(kind="pure_math", english="e", status="not_required").status == "unverified"


def test_real_contradictions_still_fail():
    with pytest.raises(ValidationError):
        MathClaim(kind="physics", english="e", status="proved", lean_statement="theorem t : True")
    with pytest.raises(ValidationError):
        MathClaim(kind="physics", english="e", status="unverified", lean_statement="theorem t : True")
    with pytest.raises(ValidationError):
        MathClaim(kind="pure_math", english="e", status="proved")
