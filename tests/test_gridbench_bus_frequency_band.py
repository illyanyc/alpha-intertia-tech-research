"""Grid epoch 20261211T223515Z-c4caf8: the notebook summed bus-frequency gains over harmonics up to 20 Hz. The
classical model's bus frequency has a derivative feedthrough, so the gain grows like w and the high harmonics set
the "critical job" (11.5 MW at f0 = 1.49 Hz for every variant). Within 2 Hz, base Kundur gives about 261 MW."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sandbox" / "data" / "energy-grid"))
import gridbench.network as gb  # noqa: E402


def model():
    return gb.classical_model(gb.load_case("kundur_two_area"), forced_bus=7, zeta=0.05)


def test_bus_frequency_above_the_electromechanical_band_is_refused_with_the_reason():
    with pytest.raises(ValueError, match="derivative feedthrough"):
        gb.frequency_response(model(), [0.5, 10.0], "bus_frequency")
    with pytest.raises(ValueError, match="Truncate the harmonics"):
        gb.peak_gain(model(), (0.5, 20.0), "bus_frequency")


def test_in_band_and_other_quantities_still_work():
    m = model()
    g, _ = gb.frequency_response(m, [0.5, 2.0, 3.0], "bus_frequency")
    assert np.all(np.isfinite(g))
    gb.frequency_response(m, [10.0, 20.0], "gen_frequency")
    assert gb.peak_gain(m, (0.01, 2.0), "bus_frequency")["peak"] > 0
