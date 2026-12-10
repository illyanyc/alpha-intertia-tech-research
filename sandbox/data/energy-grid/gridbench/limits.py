"""The declared amplitude limit L, its alternates, and typical oscillation-mode bands, with their sources."""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def limits() -> dict:
    return json.loads((DATA / "limits.json").read_text())


def default_limit() -> dict:
    """The default L: name, value, unit, what it applies to, and the source keys it rests on."""
    return limits()["default"]


def mode_bands() -> dict:
    return json.loads((DATA / "modes.json").read_text())
