"""A sub-question's required prediction keys are enforced on the card (G-1 epochs f539c7, 9d1f94 and 474ca2
predicted thresholds or harmonic amplitudes instead of the bounds G-1 names; G-2 re-run 89a643 gave P x g, not P)."""

from pathlib import Path

import pytest

from research.agents.solver import check_card, required_predictions
from research.epoch_configs import load_config
from research.models import EvidencePack, InputParam, MechanismCard

GRID = Path(__file__).resolve().parents[1] / "epochs" / "grid-stability-001.toml"


def card(phenomenon: str, predictions: dict[str, float]) -> MechanismCard:
    return MechanismCard(corpus="energy-grid", phenomenon=phenomenon, refused=False, statement="s", steps=[],
                         constraints=[], supported_by=[], ruled_out_by=[], falsifier="f", math_claims=[],
                         inputs=[InputParam(name="L", unit="Hz", value=0.036, source_hit_ids=[])],
                         predictions=predictions, prediction_units={k: "Hz" for k in predictions}, confidence="low")


def test_the_grid_sub_questions_name_their_required_predictions():
    cfg = load_config(GRID)
    g1, g2 = cfg.spec(0).phenomenon, cfg.spec(1).phenomenon
    assert required_predictions(g1) == ["B_uniform_hz", "B_per_harmonic_hz", "B_mode_hz", "simulated_peak_hz",
                                        "ratio_mode_to_peak"]
    assert "critical_job_mw" in required_predictions(g2)
    assert required_predictions(cfg.phenomenon) == []


def test_a_card_missing_a_required_prediction_goes_back_for_repair():
    phenomenon = load_config(GRID).spec(0).phenomenon
    pack = EvidencePack(corpus="energy-grid", phenomenon=phenomenon, support=[], contradict=[], context=[], gaps=[])
    with pytest.raises(ValueError, match="requires these prediction keys"):
        check_card(card(phenomenon, {"harmonic_a1_mw": 18.86}), pack)
    full = {k: 0.01 for k in required_predictions(phenomenon)}
    check_card(card(phenomenon, full), pack)
    refused = card(phenomenon, {}).model_copy(update={"refused": True})
    check_card(refused, pack)  # a refusal names no predictions
