"""In-memory stand-ins for Turbopuffer and the embedder. No test makes a network call."""

from __future__ import annotations

import fnmatch
import math
from typing import Any

from research.models import VECTOR_DIM


def unit(seed: int, dim: int = VECTOR_DIM) -> list[float]:
    vec = [0.0] * dim
    vec[seed % dim] = 1.0
    return vec


def mix(a: list[float], b: list[float], wa: float) -> list[float]:
    v = [wa * x + (1 - wa) * y for x, y in zip(a, b, strict=True)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _match(row: dict[str, Any], flt: Any) -> bool:
    if flt is None:
        return True
    op = flt[0]
    if op == "And":
        return all(_match(row, f) for f in flt[1])
    if op == "Or":
        return any(_match(row, f) for f in flt[1])
    field, cmp, value = flt
    v = row.get(field)
    match cmp:
        case "Eq":
            return v == value
        case "In":
            return v in value
        case "NotIn":
            return v not in value
        case "Gt":
            return v is not None and v > value
        case "Gt":
            return v is not None and v > value
        case "Gte":
            return v is not None and v >= value
        case "Lte":
            return v is not None and v <= value
        case "IGlob":
            return isinstance(v, str) and fnmatch.fnmatchcase(v.lower(), value.lower().replace("\\", ""))
        case _:
            raise AssertionError(f"fake does not support {cmp}")


def _bm25(row: dict[str, Any], rank_by: Any) -> float:
    if rank_by[0] == "Sum":
        return sum(_bm25(row, r) for r in rank_by[1])
    field, _, query = rank_by
    text = str(row.get(field) or "").lower()
    return float(sum(text.count(tok) for tok in query.lower().split()))


class FakeNamespace:
    def __init__(self, name: str) -> None:
        self.name = name
        self.rows: dict[str, dict[str, Any]] = {}
        self.writes: list[dict[str, Any]] = []
        self.warmed = 0
        self.queries: list[dict[str, Any]] = []

    async def write(self, **kw: Any) -> dict[str, Any]:
        self.writes.append(kw)
        if "delete_by_filter" in kw:
            for rid in [i for i, r in self.rows.items() if _match(r, kw["delete_by_filter"])]:
                del self.rows[rid]
        for row in kw.get("upsert_rows", []):
            self.rows[row["id"]] = dict(row)
        return {"status": "OK"}

    def _query(self, q: dict[str, Any]) -> dict[str, Any]:
        self.queries.append(q)
        if "include_attributes" in q and "exclude_attributes" in q:
            raise AssertionError("turbopuffer rejects include_attributes together with exclude_attributes")
        wanted = q.get("include_attributes")
        if isinstance(wanted, list):
            known = {"id", "vector"} | {k for r in self.rows.values() for k in r}
            unknown = [a for a in wanted if a not in known] if self.rows else []
            if unknown:
                raise AssertionError(f"turbopuffer rejects include_attributes not in the schema: {unknown}")
        rows = [r for r in self.rows.values() if _match(r, q.get("filters"))]
        if "aggregate_by" in q:
            assert set(q) <= {"aggregate_by", "filters"}, "fake supports Count aggregates without grouping"
            return {"aggregations": {label: len(rows) for label in q["aggregate_by"]}}
        rank_by = q["rank_by"]
        out: list[dict[str, Any]] = []
        if rank_by[1] == "ANN":
            qv = rank_by[2]
            for r in rows:
                cos = sum(a * b for a, b in zip(qv, r["vector"], strict=True))
                out.append({**r, "$dist": 1.0 - cos})
            out.sort(key=lambda r: r["$dist"])
        elif rank_by[0] == "Sum" or (len(rank_by) == 3 and rank_by[1] == "BM25"):
            scored = [(_bm25(r, rank_by), r) for r in rows]
            out = [{**r, "$dist": s} for s, r in sorted(scored, key=lambda t: -t[0]) if s > 0]
        else:
            field, direction = rank_by
            out = sorted(rows, key=lambda r: r.get(field) or "", reverse=direction == "desc")
        excluded = set(q.get("exclude_attributes") or [])
        out = [{k: v for k, v in r.items() if k not in excluded} for r in out[: q.get("top_k", 10)]]
        return {"rows": out}

    async def query(self, **kw: Any) -> dict[str, Any]:
        return self._query(kw)

    async def multi_query(self, **kw: Any) -> dict[str, Any]:
        return {"results": [self._query(q) for q in kw["queries"]]}

    async def hint_cache_warm(self, **kw: Any) -> dict[str, Any]:
        self.warmed += 1
        return {"status": "ACCEPTED"}


class FakeTurbopuffer:
    def __init__(self) -> None:
        self.namespaces: dict[str, FakeNamespace] = {}

    def namespace(self, namespace: str) -> FakeNamespace:
        return self.namespaces.setdefault(namespace, FakeNamespace(namespace))


class FakeEmbedder:
    def __init__(self, table: dict[str, list[float]] | None = None, default: int = 0) -> None:
        self.table = table or {}
        self.default = default
        self.calls: list[str] = []
        self.documents: list[str] = []

    async def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return self.table.get(text, unit(self.default))

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents.extend(texts)
        return [self.table.get(t, unit(self.default + len(self.documents) + i)) for i, t in enumerate(texts)]
