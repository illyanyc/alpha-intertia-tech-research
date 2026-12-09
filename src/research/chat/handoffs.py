"""Record each epoch handoff (one agent's typed output passed to the next) as a 1:1 conversation.

One conversation per (epoch, sender, recipient). Each handoff message's parent is the previous
handoff of the same epoch, so the graph view draws the epoch as one ordered chain. Tokens and cost
are the completions spent since the previous handoff. Recording never fails an epoch.

A ``listener`` (the citation agent) is called after each handoff, recorded or not.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Protocol

from pydantic import BaseModel

from research.chat.models import Conversation, Message, new_id
from research.chat.service import ConversationService
from research.models import Agenda, EpochDecision, EvidencePack, MechanismCard, ModelRun, ProductPath, RefereeReport

log = logging.getLogger("research.chat.handoffs")


HandoffListener = Callable[[str, str, str, BaseModel | str], Awaitable[None]]  # (epoch, sender, recipient, obj)


class UsageLike(Protocol):
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


def evidence_ids(obj: BaseModel | str) -> list[str]:
    if isinstance(obj, EvidencePack):
        return sorted(obj.hit_ids())
    if isinstance(obj, MechanismCard):
        cited = obj.supported_by + obj.ruled_out_by + [i for p in obj.inputs for i in p.source_hit_ids]
        return list(dict.fromkeys(cited))
    return []


def describe(obj: BaseModel | str) -> str:
    match obj:
        case str():
            return obj
        case EvidencePack():
            return (f"EvidencePack: {len(obj.support)} support, {len(obj.contradict)} contradict, "
                    f"{len(obj.context)} context, {len(obj.gaps)} gaps.")
        case MechanismCard():
            return f"MechanismCard ({'refused' if obj.refused else 'confidence ' + obj.confidence}): {obj.statement}"
        case ModelRun():
            return f"ModelRun: {'matched' if obj.matched else 'not matched'}; library {obj.library or '-'}."
        case ProductPath():
            return f"ProductPath: {'refused' if obj.refused else obj.artifact}"
        case Agenda():
            return f"Agenda: {obj.question}"
        case RefereeReport():
            return (f"RefereeReport on the {obj.artifact} (round {obj.round}): {obj.verdict}, "
                    f"{len(obj.objections)} objections. {obj.summary}").strip()
        case EpochDecision():
            return f"EpochDecision: {obj.decision}. {obj.rationale}"
        case _:
            return type(obj).__name__


class HandoffLog:
    """Per-epoch recorder. With no service it does nothing."""

    def __init__(self, service: ConversationService | None, epoch_id: str, topic: str,
                 listener: HandoffListener | None = None) -> None:
        self.service = service
        self.listener = listener
        self.epoch_id = epoch_id
        self.topic = topic
        self.last_message_id: str | None = None
        self._usage_mark = 0
        self._created: set[str] = set()

    async def record(self, sender: str, recipient: str, obj: BaseModel | str, usage: Sequence[UsageLike]) -> None:
        await self._record(sender, recipient, obj, usage)
        if self.listener is not None:
            await self.listener(self.epoch_id, sender, recipient, obj)

    async def _record(self, sender: str, recipient: str, obj: BaseModel | str, usage: Sequence[UsageLike]) -> None:
        if self.service is None:
            return
        spent = list(usage[self._usage_mark:])
        self._usage_mark = len(usage)
        try:
            conversation_id = f"h-{self.epoch_id}-{sender}-{recipient}"
            if conversation_id not in self._created:
                await self.service.save_conversation(Conversation(
                    id=conversation_id, kind="handoff", title=f"{sender} → {recipient}", topic=self.topic,
                    participants=[sender, recipient], epoch_id=self.epoch_id, status="closed", stop_reason="handoff",
                ))
                self._created.add(conversation_id)
            msg = await self.service.post(Message(
                id=new_id("m"), conversation_id=conversation_id, parent_id=self.last_message_id, sender=sender,
                recipients=[recipient], kind="handoff", content=describe(obj)[:40_000],
                payload=obj.model_dump(mode="json") if isinstance(obj, BaseModel) else None,
                model=",".join(sorted({u.model for u in spent})) or None,
                input_tokens=sum(u.input_tokens for u in spent), output_tokens=sum(u.output_tokens for u in spent),
                cost_usd=round(sum(u.cost_usd for u in spent), 6), evidence_ids=evidence_ids(obj),
            ))
            self.last_message_id = msg.id
        except Exception:  # noqa: BLE001 - a recording failure must not change the epoch outcome
            log.warning("handoff %s -> %s in %s not recorded", sender, recipient, self.epoch_id, exc_info=True)
