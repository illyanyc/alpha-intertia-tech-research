"""Graph algorithms over ``scipy.sparse`` matrices: PageRank, personalized PageRank, clusters, link scores.

Clusters use deterministic asynchronous label propagation on the undirected citation graph. It needs no
extra dependency and is stable across runs (fixed node order, ties to the smallest label). Leiden through
``igraph``/``leidenalg`` is the upgrade if cluster quality turns out to matter.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np
from scipy import sparse


class NodeIndex:
    def __init__(self, ids: Iterable[str] = ()) -> None:
        self.ids: list[str] = []
        self.pos: dict[str, int] = {}
        for i in ids:
            self.add(i)

    def add(self, node: str) -> int:
        if node not in self.pos:
            self.pos[node] = len(self.ids)
            self.ids.append(node)
        return self.pos[node]

    def __len__(self) -> int:
        return len(self.ids)


def matrix(n: int, edges: Sequence[tuple[int, int]], weights: Sequence[float] | None = None, *,
           symmetric: bool = False) -> sparse.csr_matrix:
    """``A[i, j]`` = summed weight of edges i -> j (and j -> i when symmetric). Self-loops are dropped."""
    if not edges:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    src = np.fromiter((e[0] for e in edges), dtype=np.int64, count=len(edges))
    dst = np.fromiter((e[1] for e in edges), dtype=np.int64, count=len(edges))
    w = np.ones(len(edges)) if weights is None else np.asarray(weights, dtype=np.float64)
    keep = src != dst
    src, dst, w = src[keep], dst[keep], w[keep]
    if symmetric:
        src, dst, w = np.concatenate([src, dst]), np.concatenate([dst, src]), np.concatenate([w, w])
    m = sparse.csr_matrix((w, (src, dst)), shape=(n, n))
    m.sum_duplicates()
    return m


def _walk(a: sparse.csr_matrix, teleport: np.ndarray, damping: float, iters: int, tol: float) -> np.ndarray:
    n = a.shape[0]
    out = np.asarray(a.sum(axis=1)).ravel()
    dangling = out == 0
    inv = np.zeros(n)
    inv[~dangling] = 1.0 / out[~dangling]
    pt = (sparse.diags(inv) @ a).T.tocsr()
    x = teleport.copy()
    for _ in range(iters):
        nxt = damping * (pt @ x + x[dangling].sum() * teleport) + (1 - damping) * teleport
        if np.abs(nxt - x).sum() < tol:
            return nxt
        x = nxt
    return x


def pagerank(a: sparse.csr_matrix, *, damping: float = 0.85, iters: int = 100, tol: float = 1e-10) -> np.ndarray:
    n = a.shape[0]
    if n == 0:
        return np.zeros(0)
    return _walk(a, np.full(n, 1.0 / n), damping, iters, tol)


def personalized_pagerank(a: sparse.csr_matrix, seeds: dict[int, float], *, damping: float = 0.85,
                          iters: int = 50, tol: float = 1e-9) -> np.ndarray:
    """Random walk with restart to ``seeds`` (weights are normalised). Empty seeds give zeros."""
    n = a.shape[0]
    teleport = np.zeros(n)
    for i, w in seeds.items():
        if 0 <= i < n and w > 0:
            teleport[i] += w
    if teleport.sum() == 0:
        return teleport
    teleport /= teleport.sum()
    return _walk(a, teleport, damping, iters, tol)


def label_propagation(a: sparse.csr_matrix, *, max_iter: int = 30) -> np.ndarray:
    """Deterministic asynchronous label propagation on a symmetric weighted matrix."""
    n = a.shape[0]
    labels = np.arange(n)
    indptr, indices, data = a.indptr, a.indices, a.data
    for _ in range(max_iter):
        changed = 0
        for i in range(n):
            lo, hi = indptr[i], indptr[i + 1]
            if lo == hi:
                continue
            votes: dict[int, float] = {}
            for j, w in zip(indices[lo:hi], data[lo:hi], strict=True):
                lab = int(labels[j])
                votes[lab] = votes.get(lab, 0.0) + float(w)
            best = max(votes.values())
            choice = min(lab for lab, v in votes.items() if v >= best - 1e-12)
            if choice != labels[i] and votes.get(int(labels[i]), -1.0) < best - 1e-12:
                labels[i] = choice
                changed += 1
        if not changed:
            break
    return labels


def compact_labels(labels: np.ndarray, *, min_size: int = 3) -> np.ndarray:
    """Renumber clusters 0..k-1 by size (largest first); clusters below ``min_size`` become -1."""
    sizes = Counter(int(x) for x in labels)
    order = sorted((lab for lab, s in sizes.items() if s >= min_size), key=lambda lab: (-sizes[lab], lab))
    remap = {lab: k for k, lab in enumerate(order)}
    return np.array([remap.get(int(x), -1) for x in labels], dtype=np.int64)


def adamic_adar_weights(cooc: sparse.csr_matrix) -> np.ndarray:
    """Per-node weight 1 / log(degree) for degree >= 2, else 0."""
    deg = np.asarray((cooc > 0).sum(axis=1)).ravel().astype(np.float64)
    w = np.zeros_like(deg)
    ok = deg >= 2
    w[ok] = 1.0 / np.log(deg[ok])
    return w


def gap_scores(cooc: sparse.csr_matrix, rows: Sequence[int] | None = None, *,
               min_common: int = 2) -> list[tuple[int, int, float]]:
    """Unlinked node pairs scored by Adamic-Adar over shared neighbours.

    Returns (i, j, score) with i < j, no direct edge, and at least ``min_common`` shared neighbours.
    ``rows`` restricts the left node (query-time gaps for one concept or cluster).
    """
    n = cooc.shape[0]
    if n == 0:
        return []
    binary = (cooc > 0).astype(np.float64).tocsr()
    row_ids = list(range(n)) if rows is None else [int(r) for r in rows]
    left = binary[row_ids]
    weighted = (left @ sparse.diags(adamic_adar_weights(cooc)) @ binary.T).tocsr()
    common = (left @ binary.T).tocsr()
    best: dict[tuple[int, int], float] = {}
    for r, i in enumerate(row_ids):
        linked = set(binary.indices[binary.indptr[i]:binary.indptr[i + 1]].tolist())
        counts = dict(zip(common.indices[common.indptr[r]:common.indptr[r + 1]].tolist(),
                          common.data[common.indptr[r]:common.indptr[r + 1]].tolist(), strict=True))
        lo, hi = weighted.indptr[r], weighted.indptr[r + 1]
        for j, score in zip(weighted.indices[lo:hi].tolist(), weighted.data[lo:hi].tolist(), strict=True):
            if j == i or j in linked or score <= 0 or counts.get(j, 0) < min_common:
                continue
            key = (i, j) if i < j else (j, i)
            best[key] = max(best.get(key, 0.0), float(score))
    return sorted(((a, b, s) for (a, b), s in best.items()), key=lambda t: (-t[2], t[0], t[1]))


def bridge_nodes(cooc: sparse.csr_matrix, a: int, c: int) -> list[tuple[int, float]]:
    """B nodes linked to both A and C, scored by the weaker of the two links (ABC discovery)."""
    ra, rc = cooc.getrow(a), cooc.getrow(c)
    wa = dict(zip(ra.indices.tolist(), ra.data.tolist(), strict=True))
    wc = dict(zip(rc.indices.tolist(), rc.data.tolist(), strict=True))
    shared = [(b, min(wa[b], wc[b])) for b in wa.keys() & wc.keys() if b not in (a, c)]
    return sorted(shared, key=lambda t: (-t[1], t[0]))


def normalise(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    top = max(values.values())
    return {k: (v / top if top > 0 else 0.0) for k, v in values.items()}


def log_scale(x: float) -> float:
    return math.log1p(max(x, 0.0))
