"""Per-corpus admission: a deterministic term rule, no model call, so it costs nothing and is testable."""

from __future__ import annotations

from dataclasses import dataclass

from research.discovery.models import AdmissionRule, Candidate


@dataclass(frozen=True, slots=True)
class Verdict:
    admitted: bool
    reason: str
    matched: tuple[str, ...] = ()


def admit(c: Candidate, rule: AdmissionRule) -> Verdict:
    if not c.title:
        return Verdict(False, "no title")
    if not c.abstract and not c.pdf_url:
        return Verdict(False, "no abstract and no open PDF")
    if rule.year_min is not None and c.year is not None and c.year < rule.year_min:
        return Verdict(False, f"published {c.year}, before {rule.year_min}")
    haystack = f"{c.title}\n{c.abstract}".lower()
    for term in rule.exclude:
        if term.lower() in haystack:
            return Verdict(False, f"excluded term {term!r}")
    matched = tuple(t for t in rule.include if t.lower() in haystack)
    if len(matched) < rule.min_matches:
        return Verdict(False, f"matched {len(matched)} of {rule.min_matches} required topic terms", matched)
    return Verdict(True, "admitted", matched)
