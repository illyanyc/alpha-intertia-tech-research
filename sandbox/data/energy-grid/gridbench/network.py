"""Benchmark cases, AC power flow, and the classical-machine small-signal model.

Cases are MATPOWER-format arrays (bus, gen, branch; MATPOWER column order) plus a ``machines`` table of
dynamic data. The linear model is the textbook classical model: each machine is a constant EMF behind its
transient reactance with the swing equation, loads are voltage-dependent (constant impedance by default), and
there are no exciters, governors, or stabilizers. It is a declared model, not the physical grid.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"

# MATPOWER column indices (0-based)
BUS_I, BUS_TYPE, PD, QD, GS, BS, VM, VA, BASE_KV = 0, 1, 2, 3, 4, 5, 7, 8, 9
GEN_BUS, PG, QG, VG, MBASE, GEN_STATUS = 0, 1, 2, 5, 6, 7
F_BUS, T_BUS, BR_R, BR_X, BR_B, TAP, SHIFT, BR_STATUS = 0, 1, 2, 3, 4, 8, 9, 10
PQ, PV, REF = 1, 2, 3


def cases() -> list[str]:
    return sorted(p.stem for p in (DATA / "cases").glob("*.json"))


def load_case(name: str) -> dict:
    """A case dict: ``bus``, ``gen``, ``branch`` (numpy arrays), ``machines`` (list of dicts), metadata."""
    raw = json.loads((DATA / "cases" / f"{name}.json").read_text())
    for key in ("bus", "gen", "branch"):
        raw[key] = np.array(raw[key], dtype=float)
    return raw


def _index(case: dict) -> dict[int, int]:
    return {int(b): i for i, b in enumerate(case["bus"][:, BUS_I])}


def ybus(case: dict) -> np.ndarray:
    bus, branch, base = case["bus"], case["branch"], case["base_mva"]
    idx = _index(case)
    n = len(bus)
    y = np.zeros((n, n), dtype=complex)
    for br in branch:
        if br[BR_STATUS] == 0:
            continue
        f, t = idx[int(br[F_BUS])], idx[int(br[T_BUS])]
        ys = 1.0 / complex(br[BR_R], br[BR_X])
        bc = br[BR_B]
        tap = br[TAP] if br[TAP] != 0 else 1.0
        a = tap * np.exp(1j * np.deg2rad(br[SHIFT]))
        y[f, f] += (ys + 1j * bc / 2) / (a * np.conj(a))
        y[t, t] += ys + 1j * bc / 2
        y[f, t] += -ys / np.conj(a)
        y[t, f] += -ys / a
    y[np.diag_indices(n)] += (bus[:, GS] + 1j * bus[:, BS]) / base
    return y


@dataclass
class PowerFlow:
    vm: np.ndarray  # pu
    va: np.ndarray  # rad
    sg: np.ndarray  # complex gen injection per bus, pu (net of nothing; loads separate)
    sd: np.ndarray  # complex load per bus, pu
    iterations: int
    mismatch: float

    @property
    def v(self) -> np.ndarray:
        return self.vm * np.exp(1j * self.va)


def power_flow(case: dict, *, tol: float = 1e-10, max_iter: int = 30) -> PowerFlow:
    """Newton-Raphson AC power flow (polar). Generator Q limits are not enforced."""
    bus, gen, base = case["bus"], case["gen"], case["base_mva"]
    idx = _index(case)
    n = len(bus)
    y = ybus(case)
    types = bus[:, BUS_TYPE].astype(int)
    vm = bus[:, VM].copy()
    va = np.deg2rad(bus[:, VA])
    pg = np.zeros(n)
    for g in gen:
        if g[GEN_STATUS] > 0:
            i = idx[int(g[GEN_BUS])]
            pg[i] += g[PG] / base
            if types[i] in (PV, REF):
                vm[i] = g[VG]
    sd = (bus[:, PD] + 1j * bus[:, QD]) / base
    pv, pq = np.where(types == PV)[0], np.where(types == PQ)[0]
    ref = np.where(types == REF)[0]
    if len(ref) != 1:
        raise ValueError("power flow needs exactly one reference bus")
    pvpq = np.concatenate([pv, pq])
    mis = np.inf
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007 - reported as PowerFlow.iterations
        v = vm * np.exp(1j * va)
        s = v * np.conj(y @ v)
        dp = (pg - sd.real) - s.real
        dq = -sd.imag - s.imag
        f = np.concatenate([dp[pvpq], dq[pq]])
        mis = float(np.max(np.abs(f))) if f.size else 0.0
        if mis < tol:
            break
        dv_va, dv_vm = _ds_dv(y, v)
        j11 = dv_va.real[np.ix_(pvpq, pvpq)]
        j12 = dv_vm.real[np.ix_(pvpq, pq)]
        j21 = dv_va.imag[np.ix_(pq, pvpq)]
        j22 = dv_vm.imag[np.ix_(pq, pq)]
        jac = np.block([[j11, j12], [j21, j22]])
        dx = np.linalg.solve(jac, f)
        va[pvpq] += dx[: len(pvpq)]
        vm[pq] += dx[len(pvpq):]
    else:
        raise RuntimeError(f"power flow did not converge (mismatch {mis:.2e})")
    v = vm * np.exp(1j * va)
    s = v * np.conj(y @ v)
    sg = s + sd
    sg[pq] = 0  # no generation at PQ buses
    return PowerFlow(vm=vm, va=va, sg=sg, sd=sd, iterations=it, mismatch=mis)


def _ds_dv(y: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """dS/dVa and dS/dVm (MATPOWER dSbus_dV, dense)."""
    i = y @ v
    dv = np.diag(v)
    di = np.diag(i)
    dvn = np.diag(v / np.abs(v))
    ds_dvm = dv @ np.conj(y @ dvn) + np.conj(di) @ dvn
    ds_dva = 1j * dv @ np.conj(di - y @ dv)
    return ds_dva, ds_dvm


@dataclass
class ClassicalModel:
    """x = [delta_1..delta_m (rad), domega_1..domega_m (pu speed)]; u = power drawn at ``forced_bus`` (pu on
    ``base_mva``, positive = more load). Algebraic outputs y = [theta (rad), |V| (pu)] per bus: y = Cy x + Dy u."""

    case: str
    base_mva: float
    f_hz: float
    buses: list[int]
    machine_buses: list[int]
    forced_bus: int
    A: np.ndarray
    B: np.ndarray
    Cy: np.ndarray
    Dy: np.ndarray
    H: np.ndarray  # system-base inertia constants (s)
    D: np.ndarray  # system-base damping (pu power / pu speed)
    notes: list[str] = field(default_factory=list)

    @property
    def n_machines(self) -> int:
        return len(self.machine_buses)

    def output(self, quantity: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """(C, D, labels) for gen_speed (pu), gen_frequency (Hz), bus_angle (rad), bus_voltage (pu)."""
        m, nb = self.n_machines, len(self.buses)
        if quantity == "gen_speed":
            return np.hstack([np.zeros((m, m)), np.eye(m)]), np.zeros((m, 1)), [f"gen@{b}" for b in self.machine_buses]
        if quantity == "gen_frequency":
            c, d, labels = self.output("gen_speed")
            return c * self.f_hz, d, labels
        if quantity == "bus_angle":
            return self.Cy[:nb], self.Dy[:nb], [f"bus{b}" for b in self.buses]
        if quantity == "bus_voltage":
            return self.Cy[nb:], self.Dy[nb:], [f"bus{b}" for b in self.buses]
        raise ValueError(f"unknown quantity {quantity!r}")


def machine_constants(case: dict) -> list[dict]:
    """Machines on the system base: H_sys = H * mbase / base, x'_d,sys = x'_d * base / mbase."""
    base = case["base_mva"]
    out = []
    for mc in case["machines"]:
        k = mc["mbase"] / base
        out.append({**mc, "H_sys": mc["H"] * k, "D_sys": mc.get("D", 0.0) * k,
                    "xdp_sys": mc["xd_prime"] / k, "ra_sys": mc.get("ra", 0.0) / k})
    return out


def classical_model(case: dict, forced_bus: int, *, load_p_exp: float = 2.0, load_q_exp: float = 2.0,
                    damping: float | None = None, zeta: float | None = None, zeta_ref_hz: float | None = None,
                    eps: float = 1e-6) -> ClassicalModel:
    """Linearize the classical model around the power-flow solution.

    ``load_p_exp`` / ``load_q_exp``: static load exponents (2 = constant impedance, 0 = constant power).
    ``damping``: override every machine's D (pu power / pu speed on its own base); None keeps the case data.
    ``zeta``: instead, set D_i = 4 H_i (2 pi f_ref) zeta on the system base (damping proportional to inertia),
    so the mode at ``zeta_ref_hz`` (default: the lowest undamped mode) gets damping ratio ``zeta`` and a mode at
    f gets about zeta * f_ref / f. The classical model has almost no damping of its own; any damping is declared.
    Jacobians are central differences of the exact nonlinear equations (step ``eps``).
    """
    if zeta is not None:
        if damping is not None:
            raise ValueError("pass damping or zeta, not both")
        if zeta_ref_hz is None:
            zeta_ref_hz = modes(classical_model(case, forced_bus, load_p_exp=load_p_exp, load_q_exp=load_q_exp,
                                                damping=0.0, eps=eps))[0]["freq_hz"]
        wref = 2 * np.pi * zeta_ref_hz
        case = {**case, "machines": [{**mc, "D": 4 * mc["H"] * wref * zeta} for mc in case["machines"]]}
    pf = power_flow(case)
    idx = _index(case)
    buses = [int(b) for b in case["bus"][:, BUS_I]]
    if forced_bus not in idx:
        raise ValueError(f"bus {forced_bus} is not in {case['name']}")
    y = ybus(case)
    nb = len(buses)
    ws = 2 * np.pi * case["f_hz"]
    machines = machine_constants(case)
    if damping is not None:
        machines = [{**mc, "D_sys": damping * mc["mbase"] / case["base_mva"]} for mc in machines]
    mb = [idx[int(mc["bus"])] for mc in machines]
    # split each bus's generation among its machines in proportion to mbase
    share = np.zeros(len(machines))
    for i, mc in enumerate(machines):
        same = [j for j, b in enumerate(mb) if b == mb[i]]
        share[i] = mc["mbase"] / sum(machines[j]["mbase"] for j in same)
    v0 = pf.v
    z = np.array([complex(mc["ra_sys"], mc["xdp_sys"]) for mc in machines])
    i0 = np.conj(pf.sg[mb] * share / v0[mb])
    e0 = v0[mb] + z * i0
    emag, delta0 = np.abs(e0), np.angle(e0)
    pm = (e0 * np.conj(i0)).real
    h = np.array([mc["H_sys"] for mc in machines])
    d = np.array([mc["D_sys"] for mc in machines])
    sd0, vm0 = pf.sd, pf.vm
    k = idx[forced_bus]
    m = len(machines)

    def equations(xv: np.ndarray, yv: np.ndarray, u: float) -> tuple[np.ndarray, np.ndarray]:
        dl, dw = xv[:m], xv[m:]
        th, vm = yv[:nb], yv[nb:]
        v = vm * np.exp(1j * th)
        e = emag * np.exp(1j * dl)
        ig = (e - v[mb]) / z
        pe = (e * np.conj(ig)).real
        f = np.concatenate([ws * dw, (pm - pe - d * dw) / (2 * h)])
        inj = np.zeros(nb, dtype=complex)
        np.add.at(inj, mb, v[mb] * np.conj(ig))
        load = sd0.real * (vm / vm0) ** load_p_exp + 1j * sd0.imag * (vm / vm0) ** load_q_exp
        load[k] += u
        mis = inj - load - v * np.conj(y @ v)
        return f, np.concatenate([mis.real, mis.imag])

    x0 = np.concatenate([delta0, np.zeros(m)])
    y0 = np.concatenate([pf.va, pf.vm])
    f0, g0 = equations(x0, y0, 0.0)
    if np.max(np.abs(f0)) > 1e-8 or np.max(np.abs(g0)) > 1e-8:
        raise RuntimeError("operating point is not an equilibrium of the classical model")

    def jac(which: str) -> tuple[np.ndarray, np.ndarray]:
        base = {"x": x0, "y": y0}
        vec = base.get(which)
        cols_f, cols_g = [], []
        n = 1 if which == "u" else len(vec)
        for j in range(n):
            if which == "u":
                fp, gp = equations(x0, y0, eps)
                fm, gm = equations(x0, y0, -eps)
            else:
                step = np.zeros(len(vec))
                step[j] = eps
                args_p = (x0 + step, y0) if which == "x" else (x0, y0 + step)
                args_m = (x0 - step, y0) if which == "x" else (x0, y0 - step)
                fp, gp = equations(*args_p, 0.0)
                fm, gm = equations(*args_m, 0.0)
            cols_f.append((fp - fm) / (2 * eps))
            cols_g.append((gp - gm) / (2 * eps))
        return np.array(cols_f).T, np.array(cols_g).T

    fx, gx = jac("x")
    fy, gy = jac("y")
    fu, gu = jac("u")
    gy_inv = np.linalg.inv(gy)
    a = fx - fy @ gy_inv @ gx
    b = fu - fy @ gy_inv @ gu
    cy = -gy_inv @ gx
    dy = -gy_inv @ gu
    notes = [f"classical machines, load exponents P^{load_p_exp:g} Q^{load_q_exp:g}, no exciters or governors",
             f"power flow converged in {pf.iterations} iterations (mismatch {pf.mismatch:.1e})",
             "declared damping " + (f"zeta={zeta:g} at {zeta_ref_hz:.3f} Hz" if zeta is not None
                                    else f"D (system base) = {np.round(d, 4).tolist()}")]
    return ClassicalModel(case=case["name"], base_mva=case["base_mva"], f_hz=case["f_hz"], buses=buses,
                          machine_buses=[int(mc["bus"]) for mc in machines], forced_bus=forced_bus, A=a, B=b,
                          Cy=cy, Dy=dy, H=h, D=d, notes=notes)


def modes(model: ClassicalModel, *, min_hz: float = 0.01) -> list[dict]:
    """Oscillatory modes: frequency (Hz), damping ratio, and each machine's normalized speed participation."""
    lam, vec = np.linalg.eig(model.A)
    m = model.n_machines
    out = []
    for i, ev in enumerate(lam):
        if ev.imag <= 2 * np.pi * min_hz:
            continue
        shape = np.abs(vec[m:, i])
        shape = shape / shape.max() if shape.max() > 0 else shape
        speed = {f"gen@{b}": round(float(s), 4) for b, s in zip(model.machine_buses, shape, strict=True)}
        out.append({"freq_hz": float(ev.imag / (2 * np.pi)), "damping_ratio": float(-ev.real / abs(ev)),
                    "eigenvalue": [float(ev.real), float(ev.imag)], "speed_shape": speed})
    return sorted(out, key=lambda r: r["freq_hz"])


# The electromechanical band this model describes (inter-area, sub-regional and local modes reach 2 Hz).
BUS_FREQUENCY_MAX_HZ = 3.0


def frequency_response(model: ClassicalModel, freqs_hz: np.ndarray | list[float], quantity: str = "bus_frequency",
                       ) -> tuple[np.ndarray, list[str]]:
    """Complex gain per unit of forced load power (pu on base_mva), shape (len(freqs), outputs).

    ``bus_frequency`` (Hz per pu) is jw/(2 pi) times the bus-angle response; other quantities as in
    ``ClassicalModel.output``.
    """
    freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
    if quantity == "bus_frequency" and freqs.size and float(freqs.max()) > BUS_FREQUENCY_MAX_HZ:
        raise ValueError(
            f"bus_frequency is valid only up to {BUS_FREQUENCY_MAX_HZ:g} Hz in the classical model: its algebraic "
            "network makes the bus angle step with the load, so the gain grows like w (derivative feedthrough) and "
            "harmonics above the electromechanical band would dominate any sum. Truncate the harmonics at "
            f"{BUS_FREQUENCY_MAX_HZ:g} Hz, or use gen_frequency, which has no feedthrough, for higher content.")
    q = "bus_angle" if quantity == "bus_frequency" else quantity
    c, d, labels = model.output(q)
    n = model.A.shape[0]
    out = np.empty((len(freqs), c.shape[0]), dtype=complex)
    for i, f in enumerate(freqs):
        s = 2j * np.pi * f
        g = c @ np.linalg.solve(s * np.eye(n) - model.A, model.B) + d
        out[i] = (g[:, 0] * s / (2 * np.pi)) if quantity == "bus_frequency" else g[:, 0]
    return out, labels


def peak_gain(model: ClassicalModel, band_hz: tuple[float, float], quantity: str = "bus_frequency",
              n: int = 600) -> dict:
    """Sweep |G(jw)| over the band on a log grid. Returns the worst output, its peak frequency, and every
    output's peak, in the quantity's unit per pu of forced load power. A grid sweep is not a certificate."""
    freqs = np.logspace(np.log10(band_hz[0]), np.log10(band_hz[1]), n)
    g, labels = frequency_response(model, freqs, quantity)
    mag = np.abs(g)
    per = mag.max(axis=0)
    worst = int(per.argmax())
    return {"quantity": quantity, "per_pu": True, "base_mva": model.base_mva, "worst_output": labels[worst],
            "peak": float(per[worst]), "peak_freq_hz": float(freqs[mag[:, worst].argmax()]),
            "per_output": {lbl: float(v) for lbl, v in zip(labels, per, strict=True)}}


def state_space(model: ClassicalModel, quantity: str = "gen_frequency") -> tuple[np.ndarray, ...]:
    """(A, B, C, D) for a certificate (bounded-real LMI, Lyapunov). Bus frequency is not proper (it carries the
    derivative of the input through the network), so certificates use gen_frequency, bus_angle, or bus_voltage."""
    if quantity == "bus_frequency":
        raise ValueError("bus_frequency has a derivative feedthrough; use gen_frequency, bus_angle or bus_voltage")
    c, d, _ = model.output(quantity)
    return model.A, model.B, c, d
