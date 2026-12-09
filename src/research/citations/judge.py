"""Does the cited passage support the claim? The undergrad tier judges, a validator settles.

Claims are judged in batches. A label that disagrees with the author (``contradicts`` or
``irrelevant`` for a claim the author says the passages support) is escalated to a validator tier
from a family that did not author the artifact; the validator's label is final. Labels are cached by
claim text and passages, so a re-check of a changed artifact only pays for new claims.

Every call reserves against the shared ledger under ``ledger_key`` with ``epoch_cap``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError

from research.citations.db import CitationDB
from research.citations.models import SupportLabel, SupportVerdict
from research.models_client import Completion, ModelClient, parse_json
from research.prompting import PromptLibrary
from research.scratch import sha256_json
from research.spend import SpendError

CHECK_ROLE = "citation_check"
REFEREE_ROLES = ("citation_referee_card", "citation_referee_work")
MAX_PASSAGES = 6
DISAGREES: frozenset[str] = frozenset({"contradicts", "irrelevant"})


class Passage(BaseModel):
    id: str
    title: str = ""
    locator: str = ""
    text: str


@dataclass
class Item:
    key: str  # claim hash
    claim: str
    context: str
    passages: list[Passage]


class ItemVerdict(BaseModel):
    item: int = Field(ge=0)
    label: SupportLabel
    reason: str = Field(default="", max_length=600)


class JudgeReply(BaseModel):
    verdicts: list[ItemVerdict]


def claim_hash(claim: str, passages: Sequence[Passage]) -> str:
    return sha256_json({"claim": claim.strip(), "passages": [[p.id, p.text] for p in passages]})


class Unjudged(Exception):
    """The judge could not run: no route, budget, or an invalid reply after repair."""


class SupportJudge:
    def __init__(self, models: ModelClient, prompts: PromptLibrary, db: CitationDB, *, batch_size: int) -> None:
        self.models = models
        self.prompts = prompts
        self.db = db
        self.batch_size = batch_size
        self.cost_usd = 0.0

    @property
    def available(self) -> bool:
        return CHECK_ROLE in self.models.routing.agents

    def referee_role(self, author_model: str | None) -> str | None:
        """The validator route whose family differs from the author's (and from the undergrad's)."""
        routing = self.models.routing
        author = routing.family(author_model) if author_model else None
        undergrad = routing.family(routing.agents[CHECK_ROLE].model) if CHECK_ROLE in routing.agents else None
        for role in REFEREE_ROLES:
            if role not in routing.agents:
                continue
            family = routing.family(routing.agents[role].model)
            if family is not None and family != author and family != undergrad:
                return role
        return None

    async def judge(self, items: list[Item], *, ledger_key: str, epoch_cap: float | None,
                    author_model: str | None) -> dict[str, SupportVerdict]:
        """Labels by item key. Raises ``Unjudged`` only if nothing could be judged; a partial run
        returns what it has, and the caller reports the rest as unjudged."""
        out: dict[str, SupportVerdict] = {}
        todo: list[Item] = []
        for item in items:
            cached = await self.db.get_judgment(item.key)
            if cached is not None:
                out[item.key] = cached
            else:
                todo.append(item)
        if not todo:
            return out
        if not self.available:
            raise Unjudged("no citation_check route in config/models.toml")
        check_model = self.models.routing.agents[CHECK_ROLE].model
        first: dict[str, ItemVerdict] = {}
        error = ""
        for batch in _chunks(todo, self.batch_size):
            try:
                labels = await self._call(CHECK_ROLE, batch, ledger_key, epoch_cap, escalated=False)
            except Unjudged as exc:
                error = str(exc)
                break
            first.update({batch[v.item].key: v for v in labels})
        disputed = [i for i in todo if i.key in first and first[i.key].label in DISAGREES]
        settled: dict[str, tuple[ItemVerdict, str]] = {}
        role = self.referee_role(author_model)
        if disputed and role is not None:
            for batch in _chunks(disputed, self.batch_size):
                try:
                    labels = await self._call(role, batch, ledger_key, epoch_cap, escalated=True)
                except Unjudged as exc:
                    error = str(exc)
                    break
                model = self.models.routing.agents[role].model
                settled.update({batch[v.item].key: (v, model) for v in labels})
        for item in todo:
            v = first.get(item.key)
            if v is None:
                continue
            if item.key in settled:
                s, model = settled[item.key]
                verdict = SupportVerdict(label=s.label, reason=s.reason, model=model, escalated_from=v.label,
                                         first_model=check_model)
            elif v.label in DISAGREES:
                continue  # a dispute nobody could settle stays unjudged
            else:
                verdict = SupportVerdict(label=v.label, reason=v.reason, model=check_model)
            out[item.key] = verdict
            await self.db.put_judgment(item.key, verdict)
        if not out and error:
            raise Unjudged(error)
        return out

    async def _call(self, role: str, batch: list[Item], ledger_key: str, epoch_cap: float | None,
                    *, escalated: bool) -> list[ItemVerdict]:
        system = f"{self.prompts.header}\n\n{self.prompts.render('citation')}"
        payload = [{"item": n, "claim": i.claim, "context": i.context,
                    "passages": [p.model_dump() for p in i.passages[:MAX_PASSAGES]]} for n, i in enumerate(batch)]
        user = (("A first reader disagreed with the author on these claims. Give your own reading.\n\n"
                 if escalated else "")
                + f"Items:\n{json.dumps(payload, ensure_ascii=False, indent=1)}\n\n"
                  f"Return one verdict per item, items 0 to {len(batch) - 1}.")
        prompt = user
        last_error = ""
        for attempt in range(1, self.models.routing.retry("json_repair", 2) + 2):
            try:
                completion: Completion = await self.models.complete(ledger_key, role, system, prompt,
                                                                    attempt=attempt, epoch_cap=epoch_cap)
            except SpendError as exc:
                raise Unjudged(f"budget: {exc}") from exc
            except (RuntimeError, ValueError) as exc:
                raise Unjudged(f"{type(exc).__name__}: {exc}") from exc
            self.cost_usd += completion.cost_usd
            try:
                reply = JudgeReply.model_validate(parse_json(completion.text))
                got = {v.item for v in reply.verdicts}
                if got != set(range(len(batch))):
                    raise ValueError(f"expected one verdict for each item 0..{len(batch) - 1}, got {sorted(got)}")
                return reply.verdicts
            except (ValueError, ValidationError) as exc:
                last_error = str(exc)[:1000]
                prompt = f"{user}\n\nYour previous reply was rejected:\n{last_error}\nReturn only JSON."
        raise Unjudged(f"{role}: invalid verdicts after repair: {last_error}")


def _chunks(items: list[Item], size: int) -> list[list[Item]]:
    return [items[i:i + size] for i in range(0, len(items), size)]
