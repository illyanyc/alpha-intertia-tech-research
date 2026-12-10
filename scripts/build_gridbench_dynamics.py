"""Regenerate gridbench dynamic data (governors, exciters, PSS, machine dynamics) and its data card.

Sources, at pinned commits:
  * OpenIPSL (BSD-3-Clause): Kundur two-area GENROU + SEXS (Examples/TwoAreas/Groups/PSSE/AVR), IEEE 9 and
    IEEE 14 machines and AVRTypeII exciters (Examples/IEEE9, Examples/IEEE14).
  * ANDES (GPL-3.0-or-later) case workbooks: Kundur TGOV1 governors, EXDC2 exciters and an IEEEST PSS;
    IEEE 14 TGOV1 governors and ESST3A/EXST1 exciters; IEEE 39 GENROU, TGOV1N, IEEEX1 and IEEEST.
Every block records its source URL and license. Needs network; run by hand, then commit the outputs:

    uv run --with openpyxl python scripts/build_gridbench_dynamics.py
"""

from __future__ import annotations

import io
import json
import re
import urllib.request
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "sandbox" / "data" / "energy-grid"
OUT = PACK / "gridbench" / "data" / "dynamics.json"
CARD = PACK / "cards" / "controller-dynamics.md"
OPENIPSL_SHA = "982f5ea6b069e087b5d898359b959edf9c144e9e"
ANDES_SHA = "9341e6270cec68ebf118e67e612d28c85bc000b8"
OPENIPSL_RAW = f"https://raw.githubusercontent.com/OpenIPSL/OpenIPSL/{OPENIPSL_SHA}/OpenIPSL/Examples"
ANDES_RAW = f"https://raw.githubusercontent.com/CURENT/andes/{ANDES_SHA}/andes/cases"
BSD = "BSD-3-Clause (OpenIPSL)"
GPL = "GPL-3.0-or-later (ANDES case data)"

# OpenIPSL files: bus -> file. Kundur units sit at buses 1-4; IEEE 9 Gen1-3 at buses 1-3.
OPENIPSL_UNITS = {
    "kundur_two_area": {b: f"TwoAreas/Groups/PSSE/AVR/G{b}.mo" for b in (1, 2, 3, 4)},
    "ieee9": {1: "IEEE9/Generation_Groups/Gen1.mo", 2: "IEEE9/Generation_Groups/Gen2.mo",
              3: "IEEE9/Generation_Groups/Gen3.mo"},
    "ieee14": {b: f"IEEE14/Generation_Groups/GroupBus{b}.mo" for b in (1, 2, 3, 6, 8)},
}
MACHINE_MODELS = ("GENROU", "Order4", "Order5_Type2", "Order6")
EXCITER_MODELS = ("SEXS", "AVRTypeII")
ANDES_FILES = {
    "kundur_two_area": ["kundur/kundur_full.xlsx", "kundur/kundur_ieeest.xlsx"],
    "ieee14": ["ieee14/ieee14_full.xlsx"],
    "ieee39": ["ieee39/ieee39_full.xlsx"],
}
ANDES_ROLES = {"GENROU": "machine", "TGOV1": "governor", "TGOV1N": "governor", "IEEEG1": "governor",
               "EXDC2": "exciter", "IEEEX1": "exciter", "ESST3A": "exciter", "EXST1": "exciter", "SEXS": "exciter",
               "IEEEST": "pss", "ST2CUT": "pss"}
SKIP = {"uid", "idx", "u", "name", "syn", "avr", "gen", "coi", "busr", "busf", "bus", "MODE"}


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "alpha-inertia-research/0.1 (gridbench build)"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https URLs
        return resp.read()


def modelica_blocks(text: str) -> dict[str, dict[str, float]]:
    """Component declarations `Lib.Model name(p=v, ...)` -> {model: {param: value}} for numeric params."""
    out: dict[str, dict[str, float]] = {}
    for m in re.finditer(r"OpenIPSL\.Electrical\.[\w.]+\.(\w+)\s+\w+\s*\((.*?)\)\s*annotation", text, re.S):
        params = {}
        for k, v in re.findall(r"(\w+)\s*=\s*([-+0-9.eE*]+)\s*(?:,|$)", m.group(2)):
            try:
                params[k] = float(eval(v, {"__builtins__": {}}))  # noqa: S307 - literals like 2*5.148
            except (SyntaxError, NameError, TypeError):
                continue
        out[m.group(1)] = params
    return out


def openipsl_units(case: str) -> dict[int, dict]:
    units: dict[int, dict] = {}
    for bus, path in OPENIPSL_UNITS.get(case, {}).items():
        url = f"{OPENIPSL_RAW}/{path}"
        blocks = modelica_blocks(fetch(url).decode())
        unit: dict = {}
        for model, params in blocks.items():
            role = "machine" if model in MACHINE_MODELS else "exciter" if model in EXCITER_MODELS else None
            if role:
                unit[role] = {"model": model, "params": params, "source": url, "license": BSD}
        units[bus] = unit
    return units


def andes_units(case: str) -> dict[int, dict]:
    units: dict[int, dict] = {}
    for rel in ANDES_FILES.get(case, []):
        url = f"{ANDES_RAW}/{rel}"
        wb = openpyxl.load_workbook(io.BytesIO(fetch(url)), read_only=True, data_only=True)
        sheets = {s: list(wb[s].iter_rows(values_only=True)) for s in wb.sheetnames if s in ANDES_ROLES}
        rows = {s: [dict(zip(r[0], v, strict=False)) for v in r[1:] if any(x is not None for x in v)]
                for s, r in sheets.items()}
        gen_bus = {g["idx"]: int(g["bus"]) for g in rows.get("GENROU", [])}
        avr_gen = {}
        for model, items in rows.items():
            role = ANDES_ROLES[model]
            for item in items:
                if role == "machine":
                    bus = int(item["bus"])
                elif role in ("governor", "exciter"):
                    bus = gen_bus.get(item.get("syn"))
                    if role == "exciter":
                        avr_gen[item["idx"]] = item.get("syn")
                else:
                    bus = gen_bus.get(avr_gen.get(item.get("avr")))
                if bus is None:
                    continue
                params = {k: float(v) for k, v in item.items() if k not in SKIP and isinstance(v, int | float)}
                units.setdefault(bus, {})[role] = {"model": model, "params": params, "source": url, "license": GPL}
    return units


def build() -> dict:
    data: dict = {"_about": "Governor, exciter, PSS and machine dynamic data per generator bus; per-block source "
                            "and license. Card: gridbench-controller-dynamics."}
    for case in ("kundur_two_area", "ieee9", "ieee14", "ieee39"):
        merged: dict[int, dict] = {}
        for bus, unit in andes_units(case).items():
            merged.setdefault(bus, {}).update(unit)
        for bus, unit in openipsl_units(case).items():  # BSD data wins where both exist
            merged.setdefault(bus, {}).update(unit)
        data[case] = {"units": [{"bus": b, **merged[b]} for b in sorted(merged)]}
    return data


def card(data: dict) -> str:
    lines = [
        "# Generator controls and machine dynamics: governors, exciters, PSS (gridbench data card)", "",
        "## What it is and where it comes from", "",
        "Per-generator dynamic data for the gridbench benchmark cases: synchronous-machine parameters, excitation "
        "systems (AVR), turbine governors, and power system stabilizers (PSS), as published in two open dynamic "
        f"datasets. OpenIPSL (BSD-3-Clause, commit {OPENIPSL_SHA}) supplies the Kundur two-area GENROU machines and "
        "SEXS exciters (Kundur 1994, Example 12.6) and the IEEE 9-bus and IEEE 14-bus machines and AVRTypeII "
        f"exciters. ANDES (GPL-3.0-or-later, commit {ANDES_SHA}) supplies the Kundur TGOV1 governors, EXDC2 exciters "
        "and IEEEST stabilizer, the IEEE 14-bus TGOV1 governors and ESST3A/EXST1 exciters, and the IEEE 39-bus "
        "GENROU, TGOV1N, IEEEX1 and IEEEST data. Where both supply a block, the OpenIPSL value is used. Parameters are "
        "per unit on the machine base (Sn, MVA) unless the model defines otherwise; time constants are in seconds. "
        "In the notebook sandbox: gridbench.dynamics(case).",
        "", "No open source found here supplies governors or stabilizers for the IEEE 9-bus case; its units carry "
        "machine and exciter data only.", ""]
    for case, label in (("kundur_two_area", "Kundur two-area"), ("ieee9", "IEEE 9-bus"), ("ieee14", "IEEE 14-bus"),
                        ("ieee39", "IEEE 39-bus")):
        lines += [f"## {label}", ""]
        for unit in data[case]["units"]:
            parts = []
            for role in ("machine", "exciter", "governor", "pss"):
                block = unit.get(role)
                if block:
                    vals = ", ".join(f"{k}={v:g}" for k, v in block["params"].items())
                    parts.append(f"{role} {block['model']}: {vals}")
            lines.append(f"Generator at bus {unit['bus']}. " + ". ".join(parts) + ".")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    data = build()
    OUT.write_text(json.dumps(data, indent=1, sort_keys=False) + "\n")
    CARD.write_text(card(data))
    print(f"wrote {OUT.relative_to(ROOT)} and {CARD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
