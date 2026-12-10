"""wmbench: the world-models reference pack for notebook jobs (NumPy only, offline).

Benchmark metadata (``benchmarks()``) with licenses and the values their data cards state, plus small synthetic
generators for the falsifiable experiments the agenda asks for. Benchmark videos and question sets are not
shipped: several licenses forbid redistribution (Something-Something v2) or limit use to evaluation (IntPhys 2).

    import wmbench as wb
    wb.benchmarks()["intphys2"]["human_accuracy"]
    pairs = wb.voe_pairs(200, concept="permanence", seed=0)
    wb.pairwise_accuracy(score_possible, score_impossible)
    stream = wb.episodic_stream(n_items=64, delays=[1, 8, 64, 512], seed=0)
    wb.recall_window(stream, window=64); wb.recall_store(stream, capacity=128); wb.recall_matrix(stream, dim=64)
    wb.training_flops(params=3e8, tokens=1e10)

A value is evidence only through a store hit id: the data cards (search their keys) are the citable sources.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
CONCEPTS = ("permanence", "continuity")


@cache
def _benchmarks() -> dict[str, dict[str, Any]]:
    return {b["id"]: b for b in json.loads((DATA / "benchmarks.json").read_text())["benchmarks"]}


def benchmarks() -> dict[str, dict[str, Any]]:
    """Benchmark id -> metadata: capability, splits, metric, chance, human and reported results, license."""
    return {k: dict(v) for k, v in _benchmarks().items()}


def benchmark(bench_id: str) -> dict[str, Any]:
    return dict(_benchmarks()[bench_id])


def sources() -> dict[str, dict[str, str]]:
    """Source key -> title, url, license (data/sources.toml)."""
    raw = tomllib.loads((DATA / "sources.toml").read_text())
    return {s["id"]: {"title": s["title"], "url": s.get("url", ""), "license": s["license"]} for s in raw["sources"]}


# --------------------------------------------------------------------------------------- intuitive physics


@dataclass(frozen=True)
class VoEPairs:
    """Matched violation-of-expectation clips: one object moving along a line behind an occluder.

    ``positions[i, k, t]`` is the true position of clip k (0 possible, 1 impossible) of pair i at step t, NaN
    where the object does not exist. ``frames`` renders each step as a 1-D image of ``width`` pixels (object = 1,
    occluder = 0.5 painted over it). ``visible`` marks steps where the object is in view.
    """

    positions: np.ndarray  # (n, 2, steps)
    frames: np.ndarray  # (n, 2, steps, width)
    visible: np.ndarray  # (n, 2, steps) bool
    occluder: tuple[float, float]
    concept: str


def voe_pairs(n: int, *, concept: str = "permanence", steps: int = 40, width: int = 32,
              occluder: tuple[float, float] = (0.4, 0.6), noise: float = 0.0, seed: int = 0) -> VoEPairs:
    """``n`` possible/impossible pairs. permanence: the object vanishes behind the occluder and never comes out.
    continuity: it comes out displaced by a jump it could not have made at its speed. Possible clips follow the
    same constant-velocity path throughout. Starts and speeds are drawn so the object crosses the occluder."""
    if concept not in CONCEPTS:
        raise ValueError(f"concept must be one of {CONCEPTS}")
    rng = np.random.default_rng(seed)
    t = np.arange(steps)
    x0 = rng.uniform(0.0, 0.2, n)
    v = rng.uniform(0.7, 0.9, n) / steps  # crosses the 0..1 line within the clip
    path = x0[:, None] + v[:, None] * t[None, :] + noise * rng.standard_normal((n, steps))
    pos = np.stack([path, path.copy()], axis=1)
    lo, hi = occluder
    behind = (path >= lo) & (path <= hi)
    exit_step = np.where(behind.any(1), steps - 1 - np.argmax(behind[:, ::-1], axis=1), steps - 1)
    after = t[None, :] > exit_step[:, None]
    if concept == "permanence":
        pos[:, 1][after] = np.nan
    else:
        jump = rng.uniform(0.15, 0.25, n)
        pos[:, 1] = np.where(after, path + jump[:, None], path)
    c_lo, c_hi = int(lo * width), int(np.ceil(hi * width))
    cols = np.floor(np.nan_to_num(pos, nan=-1.0) * width).astype(int)
    vis = ~np.isnan(pos) & (cols >= 0) & (cols < width) & ((cols < c_lo) | (cols >= c_hi))
    frames = np.zeros((n, 2, steps, width))
    frames[..., c_lo:c_hi] = 0.5
    ii, kk, tt = np.nonzero(vis)
    frames[ii, kk, tt, cols[ii, kk, tt]] = 1.0
    return VoEPairs(positions=pos, frames=frames, visible=vis, occluder=occluder, concept=concept)


def pairwise_accuracy(score_possible: np.ndarray, score_impossible: np.ndarray) -> float:
    """Fraction of pairs whose impossible clip is the more surprising one (ties count half); chance is 0.5."""
    a, b = np.asarray(score_possible, float), np.asarray(score_impossible, float)
    return float(np.mean((b > a) + 0.5 * (b == a)))


def shuffled_time(frames: np.ndarray, seed: int = 0) -> np.ndarray:
    """Null model input: each clip's frames in a random order (the same permutation for both clips of a pair)."""
    rng = np.random.default_rng(seed)
    out = frames.copy()
    for i in range(frames.shape[0]):
        perm = rng.permutation(frames.shape[2])
        out[i] = frames[i][:, perm]
    return out


# --------------------------------------------------------------------------------------------- memory


@dataclass(frozen=True)
class EpisodicStream:
    """Writes (key, value) at step ``write_step``, each queried once at ``write_step + delay``; other writes in
    between are interference. Keys are unique per item; values are drawn from ``n_values`` symbols."""

    keys: np.ndarray  # (n_items,)
    values: np.ndarray  # (n_items,)
    write_step: np.ndarray  # (n_items,)
    delay: np.ndarray  # (n_items,)
    n_values: int


def episodic_stream(n_items: int = 64, *, delays: list[int] | None = None, n_values: int = 16,
                    seed: int = 0) -> EpisodicStream:
    """``n_items`` items per delay in ``delays``, written one per step in random order."""
    rng = np.random.default_rng(seed)
    delays = delays or [1, 8, 64, 512]
    d = np.repeat(np.asarray(delays), n_items)
    order = rng.permutation(len(d))
    return EpisodicStream(keys=np.arange(len(d)), values=rng.integers(0, n_values, len(d)),
                          write_step=order, delay=d, n_values=n_values)


def _by_delay(stream: EpisodicStream, correct: np.ndarray) -> dict[int, float]:
    return {int(dl): float(correct[stream.delay == dl].mean()) for dl in np.unique(stream.delay)}


def _between(stream: EpisodicStream) -> np.ndarray:
    """Writes that land after each item's write and at or before its query (the interference it faces)."""
    return np.array([int(np.sum((stream.write_step > w) & (stream.write_step <= w + dl)))
                     for w, dl in zip(stream.write_step, stream.delay, strict=True)])


def recall_window(stream: EpisodicStream, window: int, seed: int = 0) -> dict[int, float]:
    """Working memory as a context window of ``window`` steps: exact recall within it, a guess beyond it."""
    rng = np.random.default_rng(seed)
    guess = rng.integers(0, stream.n_values, len(stream.keys)) == stream.values
    return _by_delay(stream, np.where(stream.delay <= window, True, guess))


def recall_store(stream: EpisodicStream, capacity: int, seed: int = 0) -> dict[int, float]:
    """Episodic store of ``capacity`` exact records with first-in-first-out eviction."""
    rng = np.random.default_rng(seed)
    guess = rng.integers(0, stream.n_values, len(stream.keys)) == stream.values
    return _by_delay(stream, np.where(_between(stream) < capacity, True, guess))


def recall_matrix(stream: EpisodicStream, dim: int, decay: float = 0.98, seed: int = 0) -> dict[int, float]:
    """A fixed-size recurrent state: an outer-product associative memory M (dim x dim). Each write (one per step)
    sets M to decay * M + value_vec key_vec^T; recall decodes M key_vec against the value codebook. Older items
    fade and newer writes interfere, so recall falls with delay; decay = 1 keeps every item at full weight."""
    rng = np.random.default_rng(seed)
    kv = rng.standard_normal((len(stream.keys), dim)) / np.sqrt(dim)
    book = rng.standard_normal((stream.n_values, dim)) / np.sqrt(dim)
    order = np.argsort(stream.write_step)
    correct = np.zeros(len(stream.keys), bool)
    queries = sorted(range(len(stream.keys)), key=lambda i: stream.write_step[i] + stream.delay[i])
    m = np.zeros((dim, dim))
    w = 0
    for i in queries:
        q_step = stream.write_step[i] + stream.delay[i]
        while w < len(order) and stream.write_step[order[w]] <= q_step:
            j = order[w]
            m = decay * m + np.outer(book[stream.values[j]], kv[j])
            w += 1
        correct[i] = int(np.argmax(book @ (m @ kv[i]))) == stream.values[i]
    return _by_delay(stream, correct)


# --------------------------------------------------------------------------------------------- compute


def training_flops(params: float, tokens: float) -> float:
    """Dense-transformer training compute, C ~ 6 N D (Kaplan et al. 2020, card wmbench-scaling)."""
    return 6.0 * float(params) * float(tokens)
