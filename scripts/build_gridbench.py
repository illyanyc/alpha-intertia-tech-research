"""Regenerate sandbox/data/energy-grid/gridbench/data/cases/*.json from their upstream sources.

Network data: MATPOWER case files at a pinned commit (case9, case14, case39), and the Kundur two-area
system built from Kundur, Power System Stability and Control (1994), Example 12.6, as implemented in OpenIPSL
(BSD-3-Clause) at a pinned commit. Machine data: OpenIPSL (IEEE 9, IEEE 14, Kundur) and Athay, Podmore and
Virmani (1979) via Pai (1989) for the IEEE 39-bus system (table reproduced at the Kitami Institute of
Technology page linked from the ICSEG IEEE 39-bus page). Needs network; run by hand, then commit the JSON.

    uv run python scripts/build_gridbench.py
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sandbox" / "data" / "energy-grid" / "gridbench" / "data" / "cases"
MATPOWER_SHA = "b6c85b0323d20fb801cab3377c803a285d730847"
OPENIPSL_SHA = "982f5ea6b069e087b5d898359b959edf9c144e9e"
MATPOWER_URL = f"https://raw.githubusercontent.com/MATPOWER/matpower/{MATPOWER_SHA}/data/{{name}}.m"
OPENIPSL_TREE = f"https://github.com/OpenIPSL/OpenIPSL/tree/{OPENIPSL_SHA}/OpenIPSL/Examples"

BUS_COLS = ["bus_i", "type", "Pd", "Qd", "Gs", "Bs", "area", "Vm", "Va", "baseKV", "zone", "Vmax", "Vmin"]
GEN_COLS = ["bus", "Pg", "Qg", "Qmax", "Qmin", "Vg", "mBase", "status", "Pmax", "Pmin"]
BRANCH_COLS = ["fbus", "tbus", "r", "x", "b", "rateA", "rateB", "rateC", "ratio", "angle", "status", "angmin",
               "angmax"]


def machine(bus, mbase, h, xdp, *, d=0.0, xd=None, xq=None, xqp=None, td0p=None, tq0p=None, ra=0.0, xl=None):
    return {"bus": bus, "mbase": mbase, "H": h, "D": d, "xd_prime": xdp, "xd": xd, "xq": xq, "xq_prime": xqp,
            "Td0_prime": td0p, "Tq0_prime": tq0p, "ra": ra, "xl": xl}


# IEEE 39: Pai (1989) Table, units on the 100 MVA system base; unit k sits at the bus listed.
IEEE39_UNITS = [  # unit, bus, H, Ra, x'd, x'q, xd, xq, T'do, T'qo, xl
    (1, 39, 500.0, 0, 0.006, 0.008, 0.02, 0.019, 7.0, 0.7, 0.003),
    (2, 31, 30.3, 0, 0.0697, 0.170, 0.295, 0.282, 6.56, 1.5, 0.035),
    (3, 32, 35.8, 0, 0.0531, 0.0876, 0.2495, 0.237, 5.7, 1.5, 0.0304),
    (4, 33, 28.6, 0, 0.0436, 0.166, 0.262, 0.258, 5.69, 1.5, 0.0295),
    (5, 34, 26.0, 0, 0.132, 0.166, 0.67, 0.62, 5.4, 0.44, 0.054),
    (6, 35, 34.8, 0, 0.05, 0.0814, 0.254, 0.241, 7.3, 0.4, 0.0224),
    (7, 36, 26.4, 0, 0.049, 0.186, 0.295, 0.292, 5.66, 1.5, 0.0322),
    (8, 37, 24.3, 0, 0.057, 0.0911, 0.290, 0.280, 6.7, 0.41, 0.028),
    (9, 38, 34.5, 0, 0.057, 0.0587, 0.2106, 0.205, 4.79, 1.96, 0.0298),
    (10, 30, 42.0, 0, 0.031, 0.008, 0.1, 0.069, 10.2, 0.0, 0.0125),
]

CASES = {
    "ieee9": {
        "matpower": "case9",
        "title": "IEEE 9-bus (WSCC 3-machine) system",
        "machines": [  # OpenIPSL Examples/IEEE9 (PSAT order models), 100 MVA machine base, M = 2H
            machine(1, 100.0, 23.64, 0.0608, xd=0.1460, xq=0.0969, xqp=0.0969, td0p=8.96, tq0p=0.310),
            machine(2, 100.0, 6.40, 0.1198, xd=0.8958, xq=0.8645, xqp=0.1969, td0p=6.0, tq0p=0.535),
            machine(3, 100.0, 3.01, 0.1813, xd=1.3125, xq=1.2578, xqp=0.25, td0p=5.89, tq0p=0.6),
        ],
        "machine_source": f"OpenIPSL {OPENIPSL_TREE}/IEEE9/Generation_Groups (Anderson and Fouad data)",
        "source_key": "gridbench-ieee9",
    },
    "ieee14": {
        "matpower": "case14",
        "title": "IEEE 14-bus system",
        "machines": [  # OpenIPSL Examples/IEEE14 (PSAT order models), machine base Sn, M = 2H, D = 2
            machine(1, 615.0, 5.148, 0.2998, d=2.0, xd=0.8979, xq=0.646, ra=0.0, td0p=7.4),
            machine(2, 60.0, 6.54, 0.1850, d=2.0, xd=1.05, xq=0.98, xqp=0.36, td0p=6.1, tq0p=0.3, ra=0.0031),
            machine(3, 60.0, 6.54, 0.1850, d=2.0, xd=1.05, xq=0.98, xqp=0.36, td0p=6.1, tq0p=0.3, ra=0.0031),
            machine(6, 25.0, 5.06, 0.232, d=2.0, xd=1.25, xq=1.22, xqp=0.715, td0p=4.75, tq0p=1.5, ra=0.0041),
            machine(8, 25.0, 5.06, 0.232, d=2.0, xd=1.25, xq=1.22, xqp=0.715, td0p=4.75, tq0p=1.5, ra=0.0041),
        ],
        "machine_source": f"OpenIPSL {OPENIPSL_TREE}/IEEE14/Generation_Groups",
        "source_key": "gridbench-ieee14",
    },
    "ieee39": {
        "matpower": "case39",
        "title": "IEEE 39-bus (10-machine New England) system",
        "machines": [machine(bus, 100.0, h, xdp, xd=xd, xq=xq, xqp=xqp, td0p=t1, tq0p=t2, ra=ra, xl=xl)
                     for _, bus, h, ra, xdp, xqp, xd, xq, t1, t2, xl in IEEE39_UNITS],
        "machine_source": "Athay, Podmore, Virmani, IEEE Trans. PAS-98(2), 1979, doi:10.1109/TPAS.1979.319407, via "
                          "M. A. Pai, Energy Function Analysis for Power System Stability (1989); table as reproduced "
                          "at http://sys.elec.kitami-it.ac.jp/ueda/demo/WebPF/39-New-England.pdf",
        "source_key": "gridbench-ieee39",
    },
}


def parse_matpower(text: str) -> dict:
    def matrix(name: str) -> list[list[float]]:
        m = re.search(rf"mpc\.{name}\s*=\s*\[(.*?)\];", text, re.S)
        if not m:
            raise ValueError(f"no mpc.{name}")
        rows = []
        for line in m.group(1).splitlines():
            line = line.split("%", 1)[0].strip().rstrip(";")
            if line:
                rows.append([float(v) for v in line.split()])
        return rows

    base = float(re.search(r"mpc\.baseMVA\s*=\s*([\d.]+)", text).group(1))
    return {"base_mva": base, "bus": matrix("bus"), "gen": [r[:10] for r in matrix("gen")], "branch": matrix("branch")}


def kundur() -> dict:
    """Kundur Example 12.6 on a 100 MVA base: 900 MVA units, 20/230 kV step-ups (0.15 pu on 900 MVA)."""
    r, x, b = 0.0001, 0.001, 0.00175  # per km on 100 MVA, 230 kV
    lines = [(5, 6, 25), (6, 7, 10), (7, 8, 110), (7, 8, 110), (8, 9, 110), (8, 9, 110), (9, 10, 10), (10, 11, 25)]
    xt = 0.15 * 100 / 900
    branch = [[f, t, 0, xt, 0, 0, 0, 0, 0, 0, 1, -360, 360] for f, t in ((1, 5), (2, 6), (3, 11), (4, 10))]
    branch += [[f, t, r * km, x * km, b * km, 0, 0, 0, 0, 0, 1, -360, 360] for f, t, km in lines]
    def bus(i, typ=1, pd=0, qd=0, bs=0, kv=230.0, vm=1.0, va=0.0, area=1):
        return [i, typ, pd, qd, 0, bs, area, vm, va, kv, 1, 1.1, 0.9]
    buses = [bus(1, 2, kv=20, vm=1.03, va=20.2), bus(2, 2, kv=20, vm=1.01, va=10.5),
             bus(3, 3, kv=20, vm=1.03, va=-6.8, area=2), bus(4, 2, kv=20, vm=1.01, va=-17.0, area=2)]
    buses += [bus(5), bus(6), bus(7, pd=967, qd=100, bs=200), bus(8), bus(9, pd=1767, qd=100, bs=350, area=2),
              bus(10, area=2), bus(11, area=2)]
    gen = [[1, 700, 185, 9999, -9999, 1.03, 900, 1, 9999, 0], [2, 700, 235, 9999, -9999, 1.01, 900, 1, 9999, 0],
           [3, 719, 176, 9999, -9999, 1.03, 900, 1, 9999, 0], [4, 700, 202, 9999, -9999, 1.01, 900, 1, 9999, 0]]
    gens = [machine(i, 900.0, h, 0.3, xd=1.8, xq=1.7, xqp=0.55, td0p=8.0, tq0p=0.4, ra=0.0025, xl=0.2)
            for i, h in ((1, 6.5), (2, 6.5), (3, 6.175), (4, 6.175))]
    return {
        "name": "kundur_two_area", "title": "Kundur two-area, four-machine system", "base_mva": 100.0, "f_hz": 60.0,
        "bus": buses, "gen": gen, "branch": branch, "machines": gens,
        "provenance": {
            "network": "Kundur, Power System Stability and Control (McGraw-Hill, 1994), Example 12.6; as implemented "
                       f"in OpenIPSL {OPENIPSL_TREE}/TwoAreas (line r=0.0001, x=0.001, b=0.00175 pu/km on 100 MVA; "
                       "transformer 0.15 pu on 900 MVA)",
            "machines": f"Kundur Example 12.6; OpenIPSL {OPENIPSL_TREE}/TwoAreas/Groups/PSSE (GENSAL)",
            "license": "OpenIPSL is BSD-3-Clause (Copyright (c) 2016-2026 Luigi Vanfretti, ALSETLab and "
                       "contributors); the parameters are published textbook data",
        },
        "source_key": "gridbench-kundur-two-area",
        "notes": ["KD = 0 in Kundur's data (OpenIPSL uses D = 0.02 on G1 and G2); pass damping= to set one.",
                  "Bs at buses 7 and 9 are the 200 and 350 MVAr shunt capacitors."],
    }


def build(name: str, spec: dict) -> dict:
    url = MATPOWER_URL.format(name=spec["matpower"])
    with urllib.request.urlopen(url, timeout=30) as resp:  # noqa: S310 - fixed https URL
        mp = parse_matpower(resp.read().decode())
    return {
        "name": name, "title": spec["title"], "base_mva": mp["base_mva"], "f_hz": 60.0,
        "bus": mp["bus"], "gen": mp["gen"], "branch": mp["branch"], "machines": spec["machines"],
        "provenance": {
            "network": f"MATPOWER {spec['matpower']}.m at {url}",
            "machines": spec["machine_source"],
            "license": "MATPOWER case files are public-source data distributed with MATPOWER (its code is "
                       "BSD-3-Clause; the case files are not covered by that license); machine tables are "
                       "published test-system data",
        },
        "source_key": spec["source_key"],
        "notes": ["Generator Q limits are not enforced by gridbench.power_flow."],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"kundur_two_area": kundur(), **{n: build(n, s) for n, s in CASES.items()}}
    for name, case in out.items():
        case["columns"] = {"bus": BUS_COLS, "gen": GEN_COLS, "branch": BRANCH_COLS}
        (OUT / f"{name}.json").write_text(json.dumps(case, indent=1) + "\n")
        print(name, len(case["bus"]), "buses", len(case["machines"]), "machines")


if __name__ == "__main__":
    main()
