"""Who talked to whom, and in what order: the data behind the dashboard's graph view.

``edges`` aggregate sender -> recipient pairs. ``flow`` lists every message in time order with a
lane: a message continues its parent's lane if it is the parent's first reply and opens a new
lane otherwise, so branching threads show as separate lanes (the way a git graph draws branches).
"""

from __future__ import annotations

from pydantic import BaseModel

from research.chat.models import Conversation, Message

PREVIEW_CHARS = 140


class GraphNode(BaseModel):
    id: str
    sent: int
    received: int


class GraphEdge(BaseModel):
    source: str
    target: str
    count: int
    first_order: int
    message_ids: list[str]


class FlowNode(BaseModel):
    id: str
    conversation_id: str
    conversation_kind: str
    parent_id: str | None
    sender: str
    recipients: list[str]
    kind: str
    created_at: str
    order: int
    lane: int
    preview: str


class ConversationGraph(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    flow: list[FlowNode]
    lanes: int


def build_graph(conversations: list[Conversation], messages: list[Message]) -> ConversationGraph:
    kinds = {c.id: c.kind for c in conversations}
    ordered = sorted(messages, key=lambda m: (m.created_at, m.conversation_id, m.seq))
    lane_of: dict[str, int] = {}
    has_child: set[str] = set()
    next_lane = 0
    flow: list[FlowNode] = []
    sent: dict[str, int] = {}
    received: dict[str, int] = {}
    edges: dict[tuple[str, str], GraphEdge] = {}

    for order, m in enumerate(ordered):
        parent = m.parent_id if m.parent_id in lane_of else None
        if parent is not None and parent not in has_child:
            lane = lane_of[parent]
        else:
            lane, next_lane = next_lane, next_lane + 1
        if parent is not None:
            has_child.add(parent)
        lane_of[m.id] = lane
        flow.append(FlowNode(
            id=m.id, conversation_id=m.conversation_id, conversation_kind=kinds.get(m.conversation_id, "room"),
            parent_id=m.parent_id, sender=m.sender, recipients=m.recipients, kind=m.kind,
            created_at=m.created_at.isoformat(), order=order, lane=lane,
            preview=" ".join(m.content.split())[:PREVIEW_CHARS],
        ))
        sent[m.sender] = sent.get(m.sender, 0) + 1
        for r in m.recipients:
            received[r] = received.get(r, 0) + 1
            edge = edges.get((m.sender, r))
            if edge is None:
                edges[(m.sender, r)] = GraphEdge(source=m.sender, target=r, count=1, first_order=order,
                                                 message_ids=[m.id])
            else:
                edge.count += 1
                edge.message_ids.append(m.id)

    agents = sorted(set(sent) | set(received))
    return ConversationGraph(
        nodes=[GraphNode(id=a, sent=sent.get(a, 0), received=received.get(a, 0)) for a in agents],
        edges=sorted(edges.values(), key=lambda e: e.first_order),
        flow=flow,
        lanes=next_lane,
    )
