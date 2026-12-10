"""gridbench: open benchmark grid models, AI-load profiles, and the declared amplitude limit, offline.

Shipped into every energy-grid notebook job (the sandbox has no network). Typical use:

    import gridbench as gb
    case = gb.load_case("kundur_two_area")          # also ieee9, ieee14, ieee39; gb.cases() lists them
    model = gb.classical_model(case, forced_bus=7)    # linearized classical model, input = MW drawn at bus 7 (pu)
    gb.modes(model)                                   # mode frequencies (Hz) and damping ratios
    gb.peak_gain(model, (0.1, 2.0), "bus_frequency")  # worst bus, peak Hz per pu of forced load power
    A, B, C, D = gb.state_space(model, "gen_frequency")  # for an LMI / bounded-real certificate
    gb.default_limit()                                # declared L with its source keys
    gb.dynamics("kundur_two_area")                     # governor, exciter, PSS and machine data per unit
    gb.storage_specs()                                # BESS and ultracapacitor ratings, response, cost

Every number here traces to a source key in the energy-grid corpus (``gb.sources()``); cite the store hit,
not this package.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from gridbench.dynamics import dynamics, storage_specs
from gridbench.limits import default_limit, limits, mode_bands
from gridbench.loads import load_models, spectrum, training_profile, trapezoid_harmonics
from gridbench.network import (
    ClassicalModel,
    PowerFlow,
    cases,
    classical_model,
    frequency_response,
    load_case,
    machine_constants,
    modes,
    peak_gain,
    power_flow,
    state_space,
    ybus,
)


def sources() -> dict[str, dict]:
    """Source key -> title, url, license (and shelf) for every number shipped in the package."""
    raw = tomllib.loads((Path(__file__).resolve().parent / "data" / "sources.toml").read_text())
    return {s["id"]: s for s in raw["sources"]}


def mw_to_pu(mw: float, base_mva: float = 100.0) -> float:
    return mw / base_mva


__all__ = [
    "ClassicalModel", "PowerFlow", "cases", "classical_model", "default_limit", "dynamics", "frequency_response",
    "limits",
    "load_case", "load_models", "machine_constants", "mode_bands", "modes", "mw_to_pu", "peak_gain",
    "power_flow", "sources", "spectrum", "state_space", "storage_specs", "training_profile", "trapezoid_harmonics",
    "ybus",
]
