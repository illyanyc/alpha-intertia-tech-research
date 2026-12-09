"""Did an epoch get worse than the one before the change? Used to verify a merge and to roll it back."""

from __future__ import annotations

from research.epoch import EpochRecord

_RANK = {"matched": 3, "blocked": 1, "refused": 1, "budget": 0, "error": 0}


def epoch_regressions(baseline: EpochRecord, candidate: EpochRecord) -> list[str]:
    """Reasons the candidate epoch (first one on the new code) is worse than the baseline."""
    reasons: list[str] = []
    if candidate.outcome in (None, "error"):
        reasons.append(f"epoch {candidate.epoch_id} errored: {(candidate.error or 'no outcome')[:300]}")
    elif candidate.outcome == "budget" and baseline.outcome != "budget":
        reasons.append(f"epoch {candidate.epoch_id} hit a spend cap; baseline {baseline.epoch_id} did not")
    passed_before = {c.name for c in baseline.checks if c.passed}
    failing_now = sorted(c.name for c in candidate.checks if not c.passed and c.name in passed_before)
    if failing_now:
        reasons.append(f"checks that passed in {baseline.epoch_id} now fail: {', '.join(failing_now)}")
    same = baseline.spec.phenomenon == candidate.spec.phenomenon and baseline.spec.corpus == candidate.spec.corpus
    if same and _RANK.get(candidate.outcome or "error", 0) < _RANK.get(baseline.outcome or "error", 0):
        reasons.append(f"same phenomenon, outcome fell {baseline.outcome} -> {candidate.outcome}")
    return reasons
