"""Claim-bearing statements and the evidence ids they cite, per artifact type.

* EvidencePack: no claims; every hit is a source whose quote must match its stored chunk.
* MechanismCard (not refused): the statement, each step and constraint, and each input value. A
  statement cites the ids written in it (``[key#n]`` or a pack id verbatim); with none, it inherits
  the card's ``supported_by`` list. A refused card makes no claims, but its ids are still checked.
* ProductPath (not refused): each ``already_exists`` entry must name a source from the pack.
* RefereeReport: objection targets that are hit ids. Agenda and EpochDecision: ids written in them.
* Chat message: a claim-bearing message cites its ``evidence_ids`` and any ids written in it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from research.chat.models import Message
from research.checks import fold
from research.citations.identifiers import find_identifiers
from research.citations.models import ArtifactKind, Issue, Relation
from research.models import Agenda, EpochDecision, EvidencePack, Hit, MechanismCard, ProductPath, RefereeReport

BRACKET_ID = re.compile(r"\[([A-Za-z0-9_.:/\-]+#\d+)\]")
# {source key}#{n} for a chunk, {source key}#a for the abstract row (the bulk crawl and discovery write both).
NON_EVIDENCE_TARGETS = frozenset({"notebook", "path"})
NOTHING_EXISTS = re.compile(r"^\s*(no|none|nothing|not found|there is no|there are no)\b", re.I)
EVIDENCE_ID = re.compile(r"^[^#\s]+#(?:\d+|a)$")
QUOTED = re.compile(r"[\"“]([^\"“”]+)[\"”]")
CLAIM_WORDS = re.compile(
    r"\b(shows?|showed|shown|finds?|found|measured|reports?|reported|demonstrat\w*|observ\w*|proves?|proved|"
    r"establish\w*|according to|et al\.?|predicts?|bounds?|exceeds?|limits?|cannot|requires?|confirm\w*)\b",
    re.I,
)
MIN_TITLE_MATCH = 8


@dataclass
class Draft:
    claim_id: str
    text: str
    citations: list[str]
    relation: Relation = "supports"
    inherited: bool = False


@dataclass
class Extracted:
    kind: ArtifactKind
    corpus: str | None = None
    claims: list[Draft] = field(default_factory=list)
    refs: list[str] = field(default_factory=list)  # ids not tied to a claim (referee targets, pack hits)
    hits: dict[str, Hit] = field(default_factory=dict)  # hits carried by the artifact itself
    quotes: dict[str, str] = field(default_factory=dict)  # id -> quote that must match the stored chunk
    issues: list[Issue] = field(default_factory=list)
    context: str = ""  # shown to the judge beside each claim


# A reference pack's card keys share a prefix ("gridbench-", "wmbench-"); authors often drop it.
PACK_PREFIX = re.compile(r"^[a-z0-9]+bench-")


def ids_in_text(text: str, known: set[str] | None) -> list[str]:
    """Evidence ids written in ``text``. A known pack-card id also matches its short form without the pack
    prefix ("ai-load-models#3" for gridbench-ai-load-models#3) when that short form is unambiguous."""
    text = text or ""
    found = [m.group(1) for m in BRACKET_ID.finditer(text)]
    if known:
        found += [i for i in sorted(known, key=len, reverse=True) if i in text]
        short: dict[str, list[str]] = {}
        for i in known:
            if PACK_PREFIX.match(i):
                short.setdefault(PACK_PREFIX.sub("", i, count=1), []).append(i)
        hits = []
        for alias, full in short.items():
            m = re.search(rf"(?<![\w-]){re.escape(alias)}(?![\w])", text)
            if len(full) == 1 and m:
                hits.append((m.start(), full[0]))
        found += [full for _, full in sorted(hits)]
    return list(dict.fromkeys(found))


def quoted_spans(text: str, min_chars: int) -> list[str]:
    return [q.strip() for q in QUOTED.findall(text or "") if len(q.strip()) >= min_chars]


def is_claim_bearing(text: str) -> bool:
    """A statement that asserts a fact: a sentence that is not a question and carries a number, a
    reporting verb, or an identifier."""
    text = (text or "").strip()
    if not text or text == "(pass)":
        return False
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        s = sentence.strip()
        if not s or s.endswith("?"):
            continue
        if re.search(r"\d", s) or CLAIM_WORDS.search(s) or find_identifiers(s):
            return True
    return False


def match_source(entry: str, hits: dict[str, Hit]) -> Hit | None:
    """The pack hit an ``already_exists`` entry names: by id, identifier, or title."""
    folded = fold(entry)
    entry_ids = set(find_identifiers(entry))
    for hit in hits.values():
        if hit.id in entry or (entry_ids & set(find_identifiers(hit.citation))):
            return hit
        title = fold(hit.title)
        if len(title) >= MIN_TITLE_MATCH and (title in folded or (len(folded) >= MIN_TITLE_MATCH and folded in title)):
            return hit
    return None


def _card(card: MechanismCard, known: set[str] | None) -> Extracted:
    out = Extracted(kind="card", corpus=card.corpus,
                    context=f"Mechanism statement: {card.statement}\nPhenomenon: {card.phenomenon}")
    listed = card.supported_by + card.ruled_out_by + [i for p in card.inputs for i in p.source_hit_ids]
    if card.refused:
        out.refs = list(dict.fromkeys(listed))
        return out
    known_ids = (known or set()) | set(listed)
    statements = [("card.statement", card.statement)]
    statements += [(f"card.step:{i}", s) for i, s in enumerate(card.steps)]
    statements += [(f"card.constraint:{i}", s) for i, s in enumerate(card.constraints)]
    for claim_id, text in statements:
        if not text.strip():
            continue
        inline = ids_in_text(text, known_ids)
        if inline:
            out.claims.append(Draft(claim_id, text, inline))
        else:
            out.claims.append(Draft(claim_id, text, list(dict.fromkeys(card.supported_by)), inherited=True))
    for p in card.inputs:
        out.claims.append(Draft(f"card.input:{p.name}", f"{p.name} = {p.value:g} {p.unit}", list(p.source_hit_ids)))
    cited = {i for d in out.claims for i in d.citations}
    out.refs = [i for i in dict.fromkeys(listed) if i not in cited]
    return out


def _path(path: ProductPath, hits: dict[str, Hit]) -> Extracted:
    out = Extracted(kind="path", context=f"Product artifact: {path.artifact}")
    if path.refused:
        return out
    for i, entry in enumerate(path.already_exists):
        if not entry.strip() or NOTHING_EXISTS.match(entry):
            continue  # "No patent, chip or prototype ... exists" names no source to check
        if not hits:
            out.claims.append(Draft(f"path.already_exists:{i}", entry, ids_in_text(entry, None)))
            continue
        hit = match_source(entry, hits)
        if hit is None:
            out.issues.append(Issue(code="not_given", severity="block",
                                    detail=f"already_exists names a source that is not in the evidence pack: "
                                           f"{entry[:200]}"))
            continue
        out.claims.append(Draft(f"path.already_exists:{i}", entry, [hit.id], inherited=True))
    return out


def extract(obj: object, *, known: set[str] | None = None, hits: dict[str, Hit] | None = None) -> Extracted | None:
    """``known`` is the set of evidence ids the author was given (None when unknown); ``hits`` the
    pack hits behind them. Returns None for objects that carry no citations."""
    hits = hits or {}
    match obj:
        case EvidencePack():
            out = Extracted(kind="pack", corpus=obj.corpus)
            for hit in obj.all_hits():
                out.refs.append(hit.id)
                out.hits[hit.id] = hit
                out.quotes[hit.id] = hit.quote
            out.refs = list(dict.fromkeys(out.refs))
            return out
        case MechanismCard():
            return _card(obj, known)
        case ProductPath():
            return _path(obj, hits)
        case RefereeReport():
            # "notebook" and "path" are what a work referee may object to, not evidence ids
            targets = [o.target for o in obj.objections
                       if not o.target.startswith("step:") and o.target not in NON_EVIDENCE_TARGETS]
            return Extracted(kind="referee", refs=list(dict.fromkeys(targets)))
        case Agenda():
            return Extracted(kind="agenda", corpus=obj.corpus,
                             refs=ids_in_text(f"{obj.question}\n{obj.rationale}", known))
        case EpochDecision():
            return Extracted(kind="decision", refs=ids_in_text(obj.rationale, known))
        case Message():
            out = Extracted(kind="chat")
            if obj.kind != "message":
                return out
            cites = list(dict.fromkeys([*obj.evidence_ids, *ids_in_text(obj.content, known)]))
            if is_claim_bearing(obj.content) or cites:
                out.claims.append(Draft(f"chat:{obj.id}", obj.content, cites))
            return out
        case _:
            return None


def well_formed(evidence_id: str) -> bool:
    return bool(EVIDENCE_ID.match(evidence_id))
