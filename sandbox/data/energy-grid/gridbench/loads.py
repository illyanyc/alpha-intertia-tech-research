"""Synthetic AI data-center load profiles and their spectra.

``training_profile`` follows the training-workload model of Ko and Zhu (IEEE TPWRS 2026,
doi:10.1109/tpwrs.2026.3685506, eqs. 4-5 and Table I; arXiv 2508.16457): alternating compute (up) and
communication (down) phases, an iteration frequency f0, a compute-phase ratio r_tr, a mean down-phase
reduction mu_delta, and Gaussian slow and fast deviations. Defaults are the paper's Table I values (see
``data/loads.json``); they are the paper's assumptions, not measurements of any one site.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def load_models() -> dict:
    return json.loads((DATA / "loads.json").read_text())


def _defaults() -> dict[str, float]:
    return {k: v["value"] for k, v in load_models()["training_workload"]["parameters"].items()}


def training_profile(duration_s: float, dt_s: float, p_nominal_mw: float, *, seed: int = 0,
                     f0_hz: float | None = None, r_tr: float | None = None, mu_delta: float | None = None,
                     stochastic: bool = True, **overrides: float) -> tuple[np.ndarray, np.ndarray]:
    """(t, P_MW) for one training job at nominal up-phase power ``p_nominal_mw``.

    Each iteration lasts T_i = 1 / (f0 (1 + xi_i)), xi_i ~ N(0, sigma_xi^2); the up phase is r_tr,i * T_i with
    r_tr,i ~ U(r_tr_low, r_tr_high) unless ``r_tr`` is given. Up power P(1 + D_up + eta_up(t)),
    down power P(1 - D_down + eta_down(t)), D_up ~ N(0, s_D^2), D_down ~ N(mu_delta, s_D^2).
    ``stochastic=False`` gives the deterministic square wave (every deviation zero).
    """
    p = {**_defaults(), **overrides}
    rng = np.random.default_rng(seed)
    f0 = f0_hz if f0_hz is not None else rng.uniform(p["f0_low_hz"], p["f0_high_hz"])
    mu = mu_delta if mu_delta is not None else p["mu_delta"]
    t = np.arange(0.0, duration_s, dt_s)
    out = np.empty_like(t)
    start = 0.0
    while start < duration_s:
        xi = rng.normal(0, p["sigma_xi"]) if stochastic else 0.0
        period = 1.0 / (f0 * (1 + xi))
        ratio = r_tr if r_tr is not None else (rng.uniform(p["r_tr_low"], p["r_tr_high"]) if stochastic
                                               else 0.5 * (p["r_tr_low"] + p["r_tr_high"]))
        d_up = rng.normal(0, p["sigma_delta"]) if stochastic else 0.0
        d_dn = rng.normal(mu, p["sigma_delta"]) if stochastic else mu
        up = (t >= start) & (t < start + ratio * period)
        dn = (t >= start + ratio * period) & (t < start + period)
        s_up = rng.uniform(p["sigma_eta_up_low"], p["sigma_eta_up_high"]) if stochastic else 0.0
        s_dn = rng.uniform(p["sigma_eta_down_low"], p["sigma_eta_down_high"]) if stochastic else 0.0
        out[up] = p_nominal_mw * (1 + d_up + rng.normal(0, s_up, up.sum()))
        out[dn] = p_nominal_mw * (1 - d_dn + rng.normal(0, s_dn, dn.sum()))
        start += period
    return t, out


def trapezoid_harmonics(swing_mw: float, f0_hz: float, duty: float, rise_s: float,
                        n_harmonics: int = 10) -> list[dict]:
    """Amplitudes of a periodic trapezoidal pulse train (peak-to-peak ``swing_mw``, high for ``duty`` of the
    period at half height, linear edges of ``rise_s``): |c_n| = 2 A d |sinc(n d)| |sinc(n f0 rise_s)|,
    with sinc(x) = sin(pi x) / (pi x). Returns one-sided sinusoid amplitudes (MW) at n * f0."""
    if not 0 < duty < 1:
        raise ValueError("duty must be in (0, 1)")
    tr = rise_s * f0_hz
    return [{"n": n, "freq_hz": n * f0_hz, "amplitude_mw": float(2 * swing_mw * duty * abs(np.sinc(n * duty))
                                                                  * abs(np.sinc(n * tr)))}
            for n in range(1, n_harmonics + 1)]


def spectrum(p_mw: np.ndarray, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
    """One-sided amplitude spectrum (MW) of a sampled profile, mean removed, Hann window, amplitude-corrected."""
    x = np.asarray(p_mw, dtype=float) - np.mean(p_mw)
    w = np.hanning(len(x))
    amp = 2 * np.abs(np.fft.rfft(x * w)) / w.sum()
    return np.fft.rfftfreq(len(x), dt_s), amp
