"""Generator controls and machine dynamics per case, and grid-scale storage specifications, with their sources."""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def dynamics(case: str) -> list[dict]:
    """One entry per generator bus: ``machine``, ``exciter``, ``governor`` and ``pss`` blocks where published,
    each with ``model``, ``params``, ``source`` and ``license`` (card gridbench-controller-dynamics).
    Cases: kundur_two_area, ieee9 (machine and exciter only), ieee14, ieee39."""
    data = json.loads((DATA / "dynamics.json").read_text())
    if case not in data or case.startswith("_"):
        raise KeyError(f"no dynamic data for {case!r}; cases: {sorted(k for k in data if not k.startswith('_'))}")
    return data[case]["units"]


def storage_specs() -> dict:
    """Li-ion BESS and ultracapacitor ratings, response, efficiency, life and costs (card gridbench-storage-specs)."""
    return json.loads((DATA / "storage.json").read_text())
