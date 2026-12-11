"""Why a hit ranked: query-term spans in its text and, on request, how close each sentence is to the query.

Term spans are cheap and come with every search. Sentence similarity embeds the sentences of the returned hits
only (one batched call), so it is opt-in (``SearchRequest.explain``): the dashboard asks for it, agent
searches do not. Offsets are character offsets into the hit's ``quote``.
"""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, Field

STOPWORDS = frozenset(
    "a an and are as at be by for from has have in into is it its of on or that the their this to was were what "
    "when where which while with how why do does can could should would not no vs via".split()
)
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-']*")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\n{2,}")
_SUFFIXES = ("ational", "ization", "fulness", "iveness", "ations", "ation", "ments", "ement", "ities", "ings",
             "ness", "ment", "ions", "ing", "ies", "ion", "ers", "ity", "est", "ed", "es", "er", "ly", "al", "s")
MAX_SENTENCES_PER_HIT = 8
MAX_SENTENCES = 120
BEST_MARGIN = 0.03  # sentences within this cosine of the hit's best sentence are highlighted as best too


class Span(BaseModel):
    start: int
    end: int
    kind: Literal["exact", "stem", "sentence"]
    term: str | None = None  # the query term a term span matched
    similarity: float | None = None  # sentence spans: cosine of the sentence to the query
    best: bool = False  # sentence spans: among the hit's best-matching sentences


class HitMatch(BaseModel):
    """The scores behind one hit's rank, and where it matched."""

    cosine: float | None = Field(default=None, description="Cosine similarity of the chunk to the query (vector leg).")
    bm25: float | None = Field(default=None, description="BM25 score of the keyword leg (text + title).")
    bm25_rank: int | None = None
    vector_rank: int | None = None
    fused: float = Field(default=0.0, description="Reciprocal-rank-fused hybrid score (what the ranking uses).")
    visual: float | None = Field(default=None, description="Figure/frame rescore: text cosine + 4 x image cosine.")
    percent: float | None = Field(default=None, description="Cosine x 100, clamped to 0-100. Not a probability.")
    terms: list[Span] = Field(default_factory=list)
    sentences: list[Span] = Field(default_factory=list)


def stem(word: str) -> str:
    """A light suffix stripper: enough to match oscillation/oscillations/oscillating, not a full Porter stemmer."""
    w = word.lower()
    for suffix in _SUFFIXES:
        if len(w) - len(suffix) >= 4 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


def query_terms(query: str) -> list[str]:
    seen: list[str] = []
    for m in _WORD.finditer(query.lower()):
        word = m.group(0).strip("-'")
        if len(word) >= 2 and word not in STOPWORDS and word not in seen:
            seen.append(word)
    return seen


def term_spans(text: str, query: str) -> list[Span]:
    """Every word of ``text`` that is a query term (exact) or shares its stem (stem)."""
    terms = query_terms(query)
    stems = {stem(t): t for t in terms}
    out: list[Span] = []
    for m in _WORD.finditer(text):
        word = m.group(0).strip("-'").lower()
        if word in terms:
            out.append(Span(start=m.start(), end=m.start() + len(m.group(0).rstrip("-'")), kind="exact", term=word))
        elif len(word) >= 4 and (t := stems.get(stem(word))) is not None:
            out.append(Span(start=m.start(), end=m.start() + len(m.group(0).rstrip("-'")), kind="stem", term=t))
    return out


def sentence_bounds(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = 0
    for m in _SENTENCE_END.finditer(text):
        if text[start:m.start()].strip():
            out.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        out.append((start, len(text.rstrip())))
    return out


def percent(cosine: float | None) -> float | None:
    return None if cosine is None else round(max(0.0, min(1.0, cosine)) * 100, 1)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def sentence_spans(bounds: list[tuple[int, int]], sims: list[float]) -> list[Span]:
    if not bounds:
        return []
    top = max(sims)
    return [Span(start=s, end=e, kind="sentence", similarity=round(sim, 4), best=sim >= top - BEST_MARGIN)
            for (s, e), sim in zip(bounds, sims, strict=True)]
