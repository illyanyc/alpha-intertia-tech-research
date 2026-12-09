"""Verification settings and the null-model (negative-control) inputs for the modeling gate.

The null model reruns the blinded notebook on random inputs drawn by the runner from a seed. A
prediction that random inputs reproduce as well as the card's inputs do is not evidence for the
mechanism (the Kosmos radiobiology audit refuted one of three findings this way). Inputs are drawn
inside each input's stated ``[low, high]`` when the card gives one, else log-uniformly over 0.1x-10x
of the stated value; every drawn value differs from the stated one by at least ``min_shift``.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from research.models import InputParam, NullModelResult
from research.spend import CONFIG_DIR

FidelityMode = Literal["off", "auto", "required"]
_MAX_DRAWS = 50


class NullModelConfig(BaseModel):
    runs: int = Field(default=6, ge=3, le=20)
    alpha: float = Field(default=0.2, gt=0, lt=1)
    min_valid: int = Field(default=4, ge=2)
    min_shift: float = Field(default=0.05, gt=0, lt=1)

    @model_validator(mode="after")
    def _passable(self) -> NullModelConfig:
        if self.min_valid > self.runs:
            raise ValueError("min_valid cannot exceed runs")
        if 1 / (self.min_valid + 1) > self.alpha:
            raise ValueError("alpha is below the smallest p-value min_valid runs can give; nothing could pass")
        return self


class LeanFidelityConfig(BaseModel):
    comparator: FidelityMode = "auto"
    second_kernel: FidelityMode = "auto"


class VerificationConfig(BaseModel):
    null_model: NullModelConfig = Field(default_factory=NullModelConfig)
    lean: LeanFidelityConfig = Field(default_factory=LeanFidelityConfig)

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "verification.toml") -> VerificationConfig:
        return cls.model_validate(tomllib.loads(path.read_text()))


def null_seed(epoch_id: str, inputs: list[InputParam]) -> int:
    payload = json.dumps([epoch_id, [p.model_dump(mode="json") for p in inputs]], sort_keys=True)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


def _shifted(value: float, candidate: float, min_shift: float) -> bool:
    if value == 0:
        return abs(candidate) >= min_shift
    return abs(candidate - value) >= min_shift * abs(value)


def _draw(rng: random.Random, p: InputParam, min_shift: float) -> float:
    lo, hi = p.low, p.high
    for _ in range(_MAX_DRAWS):
        if lo is not None and hi is not None and hi > lo:
            if lo > 0 and hi / lo >= 10:
                candidate = math.exp(rng.uniform(math.log(lo), math.log(hi)))
            else:
                candidate = rng.uniform(lo, hi)
        elif p.value == 0:
            candidate = rng.uniform(-1.0, 1.0)
        else:
            candidate = p.value * 10 ** rng.uniform(-1.0, 1.0)
        if _shifted(p.value, candidate, min_shift):
            return candidate
    # A stated range too narrow to move the input by min_shift: fall back to the wide default.
    return p.value * (10 ** rng.choice((-1.0, 1.0))) if p.value != 0 else rng.choice((-1.0, 1.0))


def null_inputs(inputs: list[InputParam], runs: int, seed: int, min_shift: float) -> list[dict[str, float]]:
    rng = random.Random(seed)  # noqa: S311 - reproducible draws from a recorded seed, not a secret
    return [{p.name: _draw(rng, p, min_shift) for p in inputs} for _ in range(runs)]


def null_verdict(*, runs: int, valid: int, reproduced: int, cfg: NullModelConfig, seed: int) -> NullModelResult:
    if valid < cfg.min_valid:
        return NullModelResult(runs=runs, valid=valid, reproduced=reproduced, p_value=None, alpha=cfg.alpha,
                               passed=False, seed=seed,
                               detail=f"inconclusive: {valid} of {runs} random-input runs produced output "
                                      f"(need {cfg.min_valid})")
    p = (1 + reproduced) / (1 + valid)
    passed = p <= cfg.alpha
    return NullModelResult(runs=runs, valid=valid, reproduced=reproduced, p_value=round(p, 4), alpha=cfg.alpha,
                           passed=passed, seed=seed,
                           detail=f"{reproduced}/{valid} random-input runs also reproduce the prediction "
                                  f"(p={p:.3f}, alpha={cfg.alpha}): {'beat' if passed else 'did not beat'} the null")
