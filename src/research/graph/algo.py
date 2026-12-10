"""Graph algorithms over ``scipy.sparse`` matrices: PageRank, personalized PageRank, clusters, link scores.

Clusters use Leiden (modularity, igraph's C implementation) on a sparsified similarity graph: bibliographic
coupling weighted by reference rarity and cosine-normalised, cut to each node's strongest links. Raw coupling
is dense (one widely cited reference links hundreds of papers), and community detection on the dense graph
collapses into one giant cluster. The seed is fixed, so a build is reproducible.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable, Sequence

import igraph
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


def top_k_rows(m: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    """Keep each row's ``k`` largest entries."""
    rows, cols, vals = [], [], []
    for i in range(m.shape[0]):
        lo, hi = m.indptr[i], m.indptr[i + 1]
        sel = np.arange(lo, hi) if hi - lo <= k else lo + np.argpartition(-m.data[lo:hi], k - 1)[:k]
        rows.append(np.full(len(sel), i, dtype=np.int64))
        cols.append(m.indices[sel])
        vals.append(m.data[sel])
    if not rows:
        return sparse.csr_matrix(m.shape, dtype=np.float64)
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=m.shape)


def coupling_graph(n: int, n_refs: int, incidence: Sequence[tuple[int, int]], *, k: int, max_citers: int,
                   block: int = 4096) -> sparse.csr_matrix:
    """Symmetric bibliographic-coupling graph over ``n`` citing nodes, kept to each node's ``k`` strongest links.

    ``incidence`` holds (citing node, reference) pairs. A reference counts with weight log(n / citers), so rare
    shared references say more than common ones; references cited once or by more than ``max_citers`` nodes
    are dropped. Similarity is the cosine of the weighted reference vectors, computed in row blocks so memory
    stays O(n * k) rather than O(n^2).
    """
    if not incidence or n < 2:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    inc = np.asarray(incidence, dtype=np.int64)
    b = sparse.csr_matrix((np.ones(len(inc)), (inc[:, 0], inc[:, 1])), shape=(n, n_refs))
    b.sum_duplicates()
    b.data[:] = 1.0
    df = np.asarray(b.sum(axis=0)).ravel()
    idf = np.zeros(n_refs)
    ok = (df >= 2) & (df <= max_citers)
    idf[ok] = np.log(n / df[ok])
    b = (b @ sparse.diags(idf)).tocsr()
    b.eliminate_zeros()
    norms = np.sqrt(np.asarray(b.multiply(b).sum(axis=1)).ravel())
    inv = np.zeros(n)
    inv[norms > 0] = 1.0 / norms[norms > 0]
    b = (sparse.diags(inv) @ b).tocsr()
    bt = b.T.tocsr()
    parts = []
    for lo in range(0, n, block):
        s = (b[lo:lo + block] @ bt).tocoo()
        off = s.row + lo != s.col
        s = sparse.csr_matrix((s.data[off], (s.row[off], s.col[off])), shape=s.shape)
        parts.append(top_k_rows(s, k))
    top = sparse.vstack(parts).tocsr()
    return top.maximum(top.T).tocsr()


def leiden(a: sparse.csr_matrix, *, resolution: float = 1.0, seed: int = 0) -> np.ndarray:
    """Leiden communities maximising modularity on a symmetric weighted matrix; isolated nodes get their own."""
    n = a.shape[0]
    upper = sparse.triu(a, k=1).tocoo()
    if upper.nnz == 0:
        return np.arange(n)
    g = igraph.Graph(n=n, edges=np.column_stack([upper.row, upper.col]).tolist(), directed=False)
    igraph.set_random_number_generator(random.Random(seed))  # noqa: S311 - reproducible clustering, not security
    try:
        part = g.community_leiden(objective_function="modularity", weights=upper.data.tolist(),
                                  resolution=resolution, n_iterations=-1)
    finally:
        igraph.set_random_number_generator(random)
    return np.asarray(part.membership, dtype=np.int64)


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
