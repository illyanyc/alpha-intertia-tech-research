"""The research step asks the discovery service (free sources, its own caps) for literature behind its gaps,
then relabels once with the new hits (checkpoint 5665c3c9, from WM-3 epoch 20261210T200655Z-7e3f89: six gaps,
no grounded-versus-text-only pair in the store, and the discovery tool never called)."""

from agentfakes import client, seeded_store
from fakes import unit
from research.agents.base import AgentDeps
from research.agents.research import DISCOVER_LIMIT, ResearchLabels, discovery_queries, run_research
from research.discovery.models import AddedDoc, DiscoverResult
from research.discovery.service import DiscoveryRefused
from research.models import AddItemsRequest, ItemRow
from research.prompting import PromptLibrary


def test_no_gaps_means_no_discovery():
    assert discovery_queries(ResearchLabels(discover=["PIQA vision-language model"])) == []


def test_queries_are_folded_deduplicated_bounded_and_capped():
    labels = ResearchLabels(gaps=["no grounded PIQA result"],
                            discover=["  PIQA   grounded ", "piqa grounded", "ab", "x" * 500, "bAbI grounded"])
    out = discovery_queries(labels)
    assert out == ["PIQA grounded", "x" * 300] and len(out) == DISCOVER_LIMIT


class FakeDiscovery:
    """Adds one open-access paper to the store per call, like the real service's admitted write."""

    def __init__(self, store, refuse: str | None = None) -> None:
        self.store, self.refuse, self.calls = store, refuse, []

    async def discover(self, req, *, requested_by, epoch_id=None):
        self.calls.append((req.query, requested_by, epoch_id))
        if self.refuse:
            raise DiscoveryRefused(self.refuse)
        key = f"new{len(self.calls)}"
        await self.store.upsert(AddItemsRequest(corpus=req.corpus, source_key=key, rows=[ItemRow(
            id=f"{key}#0", modality="chunk", vector=unit(1), title="Grounded vs text-only on PIQA",
            text="A grounded model beats a text-only model of the same size on PIQA.", page=1)]))
        return DiscoverResult(run_id="r", corpus=req.corpus, namespace=req.corpus, query=req.query,
                              requested_by=requested_by, dry_run=False,
                              added=[AddedDoc(source_key=key, title="t", year=2025, source="arxiv", url=None,
                                              license="cc-by", modality="abstract", rows=1)])


def scripted(relabel_support):
    answers = iter([
        {"queries": ["grounded PIQA"]},
        {"support": [], "context": ["ford1995#0"], "gaps": ["no grounded-vs-text-only pair"],
         "discover": ["grounded versus text-only PIQA", "grounded PIQA comparison", "third"]},
        {"support": relabel_support, "context": ["ford1995#0"], "gaps": []},
    ])
    return lambda role, system, user: next(answers)


async def test_gaps_trigger_discovery_and_one_relabel_with_the_new_hits(tmp_path):
    store, _ = await seeded_store()
    models, provider = await client(tmp_path, scripted(["new1#0"]))
    discovery = FakeDiscovery(store)
    deps = AgentDeps(epoch_id="e-wm3", store=store, models=models, prompts=PromptLibrary(), discovery=discovery)
    pack = await run_research(deps, "negative-energy", "grounded language models on physical commonsense")
    assert [q for q, _, _ in discovery.calls] == ["grounded versus text-only PIQA", "grounded PIQA comparison"]
    assert all(by == "agent:research" and ep == "e-wm3" for _, by, ep in discovery.calls)
    assert [h.id for h in pack.support] == ["new1#0"]
    assert any("added 1 document" in g for g in pack.gaps)
    assert sum(1 for c in provider.calls if c["role"] == "research") == 3  # plan, label, one relabel


async def test_a_refused_discovery_keeps_the_first_labels(tmp_path):
    store, _ = await seeded_store()
    models, provider = await client(tmp_path, scripted(["never"]))
    discovery = FakeDiscovery(store, refuse="200 new documents already added today")
    deps = AgentDeps(epoch_id="e", store=store, models=models, prompts=PromptLibrary(), discovery=discovery)
    pack = await run_research(deps, "negative-energy", "grounded language models on physical commonsense")
    assert len(discovery.calls) == 1  # the first refusal stops the rest
    assert pack.support == [] and [h.id for h in pack.context] == ["ford1995#0"]
    assert any("did not run: 200 new documents already added today" in g for g in pack.gaps)
    assert sum(1 for c in provider.calls if c["role"] == "research") == 2


async def test_a_few_stray_label_ids_are_dropped_but_mostly_invented_labels_are_repaired(tmp_path):
    answers = iter([{"queries": ["q"]},
                    {"support": ["ford1995#0", "ford1995#7"], "context": ["ford1995#1"]},  # 1 stray of 3
                    ])
    store, _ = await seeded_store()
    models, _ = await client(tmp_path, lambda r, s, u: next(answers))
    deps = AgentDeps(epoch_id="e", store=store, models=models, prompts=PromptLibrary())
    pack = await run_research(deps, "negative-energy", "quantum inequalities")
    assert [h.id for h in pack.support] == ["ford1995#0"]
    assert any("dropped 1 labeled id" in g and "ford1995#7" in g for g in pack.gaps)

    answers2 = iter([{"queries": ["q"]}, {"support": ["x#1", "y#2"]}, {"support": ["ford1995#0"]}])
    models2, provider2 = await client(tmp_path / "b", lambda r, s, u: next(answers2))
    deps2 = AgentDeps(epoch_id="e2", store=store, models=models2, prompts=PromptLibrary())
    pack2 = await run_research(deps2, "negative-energy", "quantum inequalities")
    assert [h.id for h in pack2.support] == ["ford1995#0"] and len(provider2.calls) == 3  # repaired, not dropped
