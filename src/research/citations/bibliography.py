"""Bibliography from a report's sources: BibTeX and CSL JSON.

One entry per source (paper key), from resolved identifier metadata when there is some, else from
the stored row's title, authors, and year. Sources that are not in the store are left out.
"""

from __future__ import annotations

import re
from typing import Any

from research.citations.models import SourceCheck

_KEY_SAFE = re.compile(r"[^A-Za-z0-9_:\-]+")


def _entries(sources: list[SourceCheck]) -> list[SourceCheck]:
    by_key: dict[str, SourceCheck] = {}
    for s in sources:
        if s.in_store and s.source_key and s.source_key not in by_key:
            by_key[s.source_key] = s
    return [by_key[k] for k in sorted(by_key)]


def _bib_escape(value: str) -> str:
    value = value.replace("\\", "\\textbackslash{}")
    return re.sub(r"([{}&%$#_])", r"\\\1", value)


def bibtex(sources: list[SourceCheck]) -> str:
    out = []
    for s in _entries(sources):
        fields: dict[str, str] = {"title": s.title}
        if s.authors:
            fields["author"] = " and ".join(s.authors)
        if s.year:
            fields["year"] = str(s.year)
        kind, _, value = (s.identifier or "").partition(":")
        if kind == "doi":
            fields["doi"] = value
        elif kind == "arxiv":
            fields |= {"eprint": value, "archiveprefix": "arXiv"}
        if s.url:
            fields["url"] = s.url
        entry_type = "article" if kind == "doi" else "misc"
        body = ",\n".join(f"  {k} = {{{_bib_escape(v)}}}" for k, v in fields.items() if v)
        out.append(f"@{entry_type}{{{_KEY_SAFE.sub('_', s.source_key)},\n{body}\n}}")
    return "\n\n".join(out) + ("\n" if out else "")


def _csl_name(name: str) -> dict[str, str]:
    parts = name.strip().rsplit(" ", 1)
    return {"family": parts[-1], "given": parts[0]} if len(parts) == 2 else {"literal": name.strip()}


def csl_json(sources: list[SourceCheck]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in _entries(sources):
        kind, _, value = (s.identifier or "").partition(":")
        item: dict[str, Any] = {"id": s.source_key, "type": "article-journal" if kind == "doi" else "article",
                                "title": s.title}
        if s.authors:
            item["author"] = [_csl_name(a) for a in s.authors]
        if s.year:
            item["issued"] = {"date-parts": [[s.year]]}
        if kind == "doi":
            item["DOI"] = value
        elif kind == "arxiv":
            item["number"] = f"arXiv:{value}"
        if s.url:
            item["URL"] = s.url
        out.append(item)
    return out
