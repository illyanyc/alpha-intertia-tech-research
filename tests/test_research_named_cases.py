"""The research step retrieves the cases and datasets the PI's agenda names (epoch 20261210T080114Z-ca3e37)."""

import json
import re

from agentfakes import caps, client, prices, routing, unit
from chatfakes import PASS, RoomProvider, say, service
from fakes import FakeEmbedder, FakeTurbopuffer
from research.agents.base import AgentDeps
from research.agents.research import run_research
from research.chat.room import RoomRunner, RoomSpec
from research.models import AddItemsRequest, ItemRow
from research.models_client import ModelClient
from research.prompting import PromptLibrary
from research.refdata import named_sources, pack_for
from research.spend import SpendLedger
from research.store import Store

# The agenda the PI wrote on 2026-12-10 (abridged), and the three queries the research model wrote for it:
# none of them names the Kundur case, so its data card never reached the pack and the card was refused.
AGENDA = ('Using the Kundur two-area four-machine benchmark (gb.load_case("kundur_two_area"), card '
          'gridbench-kundur-two-area) linearized with gb.classical_model(case, forced_bus=7, zeta=declared value '
          'with a cited store hit), and the AI training load at bus 7 modeled as a periodic forcing whose harmonics '
          'a_k (card gridbench-ai-load-models) lie in a declared band from the mode bands card '
          '(gridbench-oscillation-modes): what is the numerical upper bound on peak bus-frequency deviation at '
          'every bus, and the smallest smoothing that brings it below the declared default limit L = 0.036 Hz?')
PHENOMENON = ("For a power network linearized around an operating point, with an AI training load at one bus acting "
              "as a band-limited periodic forcing input, what is a checkable upper bound on the resulting "
              "oscillation amplitude at every bus?")
QUERIES = ["gridbench amplitude limit data card peak bus-frequency deviation",
           "forced oscillation modes damping NERC mode bands",
           "AI training load model profile spectrum harmonics data card"]
KUNDUR = "gridbench-kundur-two-area"


async def grid_store() -> Store:
    """The energy-grid reference pack's data cards, as ingested on the droplet, plus unrelated papers."""
    store = Store(FakeTurbopuffer(), FakeEmbedder(default=1))
    pack = pack_for("energy-grid")
    assert pack is not None
    for n, src in enumerate(s for s in pack.sources() if s.path):
        text = (pack.root / src.path).read_text()
        paras = [p for p in text.split("\n\n") if p.strip() and not p.startswith("#")][:3]
        await store.upsert(AddItemsRequest(corpus="energy-grid", source_key=src.key, rows=[
            ItemRow(id=f"{src.key}#{i}", modality="chunk", vector=unit(n + 1), title=src.title, text=p[:1500])
            for i, p in enumerate(paras)]))
    for i in range(6):
        await store.upsert(AddItemsRequest(corpus="energy-grid", source_key=f"openalex:W{i}", rows=[
            ItemRow(id=f"openalex:W{i}#0", modality="chunk", vector=unit(20 + i), title=f"Forced oscillations {i}",
                    text="Forced oscillation sources, mode bands, damping and NERC guidance for detection.")]))
    return store


def scripted_research(seen_prompts: list[str]):
    """The research model as it behaved: the same three queries, and labels that keep only the amplitude-limit
    and AI-load hits (it never labels the Kundur card)."""

    def respond(role, system, user):
        seen_prompts.append(user)
        if "Step 1 of 2" in user:
            return {"queries": QUERIES}
        ids = re.findall(r'"id":\s*"([^"]+)"', user)
        keep = [i for i in ids if i.startswith(("gridbench-amplitude-limit#", "gridbench-ai-load-models#"))]
        return {"support": keep[:4], "context": [], "contradict": [], "gaps": []}

    return respond


def test_the_agenda_names_the_kundur_case_and_the_datasets():
    keys = [s.key for s in named_sources("energy-grid", AGENDA)]
    assert keys == [KUNDUR, "gridbench-ai-load-models", "gridbench-oscillation-modes", "gridbench-amplitude-limit",
                    "gridbench-controller-dynamics"]
    assert [s.key for s in named_sources("energy-grid", "compare the IEEE 39-bus, IEEE 9-bus and 14-bus cases")] == [
        "gridbench-ieee39", "gridbench-ieee9", "gridbench-ieee14", "gridbench-controller-dynamics"]
    assert named_sources("energy-grid", "a 139-bus network in area two") == []  # whole words only
    assert named_sources("quantum", AGENDA) == []  # no reference pack


async def test_replayed_agenda_puts_the_kundur_card_in_the_evidence_pack(tmp_path):
    seen: list[str] = []
    models, _ = await client(tmp_path, scripted_research(seen))
    deps = AgentDeps(epoch_id="e", store=await grid_store(), models=models, prompts=PromptLibrary())
    pack = await run_research(deps, "energy-grid", PHENOMENON, agenda=AGENDA)
    ids = [h.id for h in pack.support + pack.contradict + pack.context]
    assert any(i.startswith(KUNDUR + "#") for i in ids), ids
    # The whole card lands (epoch 20261210T180932Z-6515ea missed the chunk holding the Kundur loads).
    rows = len([p for p in (pack_for("energy-grid").root / "cards/kundur-two-area.md").read_text().split("\n\n")
                if p.strip() and not p.startswith("#")][:3])
    assert sorted(i for i in ids if i.startswith(KUNDUR + "#")) == [f"{KUNDUR}#{n}" for n in range(rows)]
    assert any(i.startswith("gridbench-oscillation-modes#") for i in ids)
    assert "The PI's question" in seen[0] and "Kundur two-area" in seen[0]  # the planner sees the agenda


async def test_without_the_agenda_the_same_queries_miss_the_kundur_card(tmp_path):
    """The pre-fix behavior, kept as a control: only the phenomenon, which names no case."""
    models, _ = await client(tmp_path, scripted_research([]))
    deps = AgentDeps(epoch_id="e", store=await grid_store(), models=models, prompts=PromptLibrary())
    pack = await run_research(deps, "energy-grid", PHENOMENON)
    assert not any(h.id.startswith(KUNDUR + "#") for h in pack.support + pack.contradict + pack.context)


async def test_a_room_member_searches_instead_of_ending_with_no_hit(tmp_path):
    """The inputs room ended 'UNSET, NO HIT' because members could not search; now one can."""
    store = await grid_store()

    def script(who, user, n):
        if who == "modeling" and n == 0:
            return say("", search="Kundur two-area machine data damping")
        if who == "research" and "Kundur" in user and KUNDUR + "#0" in user:
            return say("The card gives the machine data.", evidence_ids=[KUNDUR + "#0"], done=True)
        return PASS

    ledger = await SpendLedger(prices(), caps(), tmp_path / "spend.sqlite").open()
    runner = RoomRunner(ModelClient(ledger, routing(), {"fake": RoomProvider(script)}), PromptLibrary(),
                        await service(tmp_path), store=store)
    spec = RoomSpec(title="inputs", topic="Fix the declared inputs for the Kundur two-area bus-7 study",
                    participants=[{"name": "modeling", "role": "modeling"}, {"name": "research", "role": "research"}],
                    corpus="energy-grid", max_turns=4)
    conv = await runner.run(await runner.open(spec), spec)
    msgs = (await runner.conversations.thread(conv.id)).messages
    searches = [m for m in msgs if m.kind == "system" and m.payload.get("search")]
    assert searches and KUNDUR + "#0" in searches[0].content
    cited = [m for m in msgs if m.kind == "message" and m.evidence_ids]
    assert cited and cited[0].evidence_ids == [KUNDUR + "#0"]
    assert json.dumps([h.id for h in spec.evidence]).count(KUNDUR) >= 1
