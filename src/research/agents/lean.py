"""Formalizer and Lean prover agents.

The formalizer locks a Lean statement for each pure_math claim. The prover sees only that locked
statement and writes the proof term or tactic block; the runner builds the file as
``statement := proof``, so the statement bytes cannot drift. The sandbox check lives in gates.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from research.agents.base import AgentDeps
from research.models import MechanismCard
from research.prompting import PromptContext

FORBIDDEN = re.compile(r"\b(sorry|admit|axiom)\b")


class FormalizedClaim(BaseModel):
    index: int
    lean_statement: str | None


class Formalized(BaseModel):
    claims: list[FormalizedClaim]


class LeanProof(BaseModel):
    proof: str


def check_statement(statement: str) -> None:
    s = statement.strip()
    if not re.match(r"^theorem\s+[A-Za-z_][\w.']*", s):
        raise ValueError("a statement starts with `theorem <name>`")
    if ":=" in s:
        raise ValueError("the statement ends where the proof would start; no `:=`")
    if FORBIDDEN.search(s):
        raise ValueError("sorry, admit, and axiom are not allowed")


async def run_formalizer(deps: AgentDeps, card: MechanismCard) -> MechanismCard:
    targets = [(i, c) for i, c in enumerate(card.math_claims) if c.kind == "pure_math"]
    if card.refused or not targets:
        return card
    listing = "\n".join(f"{i}: {c.english}" for i, c in targets)
    task = (
        "Return JSON {\"claims\": [{\"index\": int, \"lean_statement\": string or null}]} with one entry per "
        f"index below. Lean 4 with Mathlib.\n\n{listing}"
    )
    wanted = {i for i, _ in targets}

    def validate(out: Formalized) -> None:
        if {c.index for c in out.claims} != wanted:
            raise ValueError(f"return exactly the indexes {sorted(wanted)}")
        for c in out.claims:
            if c.lean_statement is not None:
                check_statement(c.lean_statement)

    out = await deps.call_json("formalizer", PromptContext(task=task), Formalized, validate=validate)
    locked = {c.index: c.lean_statement.strip() if c.lean_statement else None for c in out.claims}
    claims = [
        claim.model_copy(update={"lean_statement": locked[i]}) if i in locked else claim
        for i, claim in enumerate(card.math_claims)
    ]
    return card.model_copy(update={"math_claims": claims})


async def run_prover(deps: AgentDeps, statement: str, feedback: str | None = None,
                     *, model: str | None = None) -> str:
    task = f"Locked statement:\n{statement}\n\nReturn JSON {{\"proof\": string}}: only what follows `:=`."
    if feedback:
        task += f"\n\nThe previous attempt failed the sandbox check:\n{feedback[:1500]}"

    def validate(p: LeanProof) -> None:
        if FORBIDDEN.search(p.proof):
            raise ValueError("sorry, admit, and axiom are not allowed")
        if re.search(r"^\s*(theorem|lemma|def|axiom|instance|example)\b", p.proof, re.M):
            raise ValueError("do not add declarations; return only the proof of the locked statement")

    out = await deps.call_json("lean", PromptContext(task=task), LeanProof, validate=validate, model=model)
    return out.proof
