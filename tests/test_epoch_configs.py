import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fakes import FakeTurbopuffer
from research.agents.modeling import NotebookDraft
from research.api import create_app
from research.bulk.pipeline import IngestConfig
from research.epoch_configs import load_all, load_config, presets, readiness
from research.prompting import PromptLibrary
from research.selfdev.scheduler import AutonomyConfig
from research.store import Store
from test_dashboard import H, make_runtime

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT / "epochs" / "grid-stability-001.toml"


def test_grid_config_parses_and_builds_a_spec():
    cfg = load_config(GRID)
    assert cfg.corpus == "energy-grid"
    spec = cfg.spec()
    assert spec.config_name == "grid-stability-001"
    assert spec.phenomenon.startswith("For a power network linearized around an operating point")
    assert "battery buffer" in spec.phenomenon
    assert cfg.budget.suggested_epoch_usd and cfg.budget.max_epochs_for_this_config == 4
    keys = {s.key for s in cfg.sources}
    assert {"nerc-large-loads-whitepaper", "tpwrs-2026-3685506", "openipsl", "zenodo-23552322"} <= keys
    assert all(s.url or s.doi for s in cfg.sources)
    assert cfg.lean["allowed_axioms"] == ["propext", "Classical.choice", "Quot.sound"]
    assert cfg.decision["continue_if"] and cfg.decision["stop_if"]


def test_every_shipped_config_is_valid():
    configs = load_all()
    assert [c.name for c in configs] == [p.stem for p in sorted((ROOT / "epochs").glob("*.toml"))]


def test_config_name_must_match_file(tmp_path):
    bad = tmp_path / "other.toml"
    bad.write_text(GRID.read_text())
    with pytest.raises(ValueError, match="must match"):
        load_config(bad)


def test_energy_grid_corpus_has_its_own_namespace():
    store = Store(FakeTurbopuffer())
    assert store.namespace_name("energy-grid") == "energy-grid"


def test_modeling_prompt_allows_cvxpy_and_version_bumped():
    lib = PromptLibrary()
    assert lib.version >= 2
    assert "CVXPY" in lib.template("modeling") and "Clarabel or SCS" in lib.template("modeling")
    NotebookDraft(library="cvxpy", cells=["import cvxpy"])
    assert "cvxpy" in (ROOT / "sandbox" / "requirements.txt").read_text()
    packages = [ln.split(">")[0].lower() for ln in (ROOT / "sandbox" / "requirements.txt").read_text().splitlines()
                if ln and not ln.startswith("#")]
    assert "mosek" not in packages


async def test_presets_endpoint_feeds_the_dashboard(tmp_path):
    settings, rt = await make_runtime(tmp_path)
    with TestClient(create_app(settings, runtime=rt)) as c:
        got = c.get("/epoch-configs", headers=H).json()
        assert got[0]["name"] == "grid-stability-001" and got[0]["corpus"] == "energy-grid"
        assert c.get("/epoch-configs").status_code == 401
    assert presets()[0].title.startswith("Stability certificates")


WM = ROOT / "epochs" / "world-models-001.toml"


def test_world_models_config_has_a_testable_agenda_and_core_sources():
    cfg = load_config(WM)
    assert cfg.corpus == "world-models"
    assert [q.id for q in cfg.agenda] == [f"WM-{i}" for i in range(1, 8)]
    areas = " ".join(q.area for q in cfg.agenda)
    for area in ("Architecture", "Memory", "Grounding", "Intuitive-physics", "curriculum", "Compute", "Evaluation"):
        assert area in areas
    assert all(q.benchmarks and q.test and q.pass_if for q in cfg.agenda)
    assert len(cfg.sources) >= 30 and len({s.key for s in cfg.sources}) == len(cfg.sources)
    hosts = {s.url.split("/")[2] for s in cfg.sources if s.url}
    assert hosts == {"arxiv.org"}


def test_agenda_focus_appends_one_sub_question_and_wraps():
    cfg = load_config(WM)
    assert cfg.spec().phenomenon == cfg.phenomenon.strip()
    first, wrapped = cfg.spec(0), cfg.spec(len(cfg.agenda))
    assert first.phenomenon == wrapped.phenomenon
    assert "Sub-question WM-1 (Architecture)" in first.phenomenon and "IntPhys 2" in first.phenomenon
    assert "Sub-question WM-2" in cfg.spec(1).phenomenon
    assert all(len(cfg.spec(i).phenomenon) <= 4000 for i in range(len(cfg.agenda)))
    assert load_config(GRID).spec().phenomenon == load_config(GRID).phenomenon.strip()


def test_g1_names_its_certificate_predictions_and_gives_the_notebook_a_recipe():
    """G-1 epochs f539c7 and 9d1f94 never computed a bound: one predicted thresholds, one harmonic amplitudes."""
    g1 = load_config(GRID).agenda[0]
    for name in ("B_uniform_hz", "B_per_harmonic_hz", "B_mode_hz", "simulated_peak_hz", "ratio_mode_to_peak"):
        assert name in g1.pass_if
    for step in ("kundur_two_area", "forced_bus=7", "gb.peak_gain", "gb.frequency_response", "gb.state_space",
                 "L = 0.036 Hz", "f0 = 0.6 Hz"):
        assert step in g1.test


def test_grid_agenda_tightens_the_bound_then_finds_the_critical_load():
    """d1f757: Kundur at a 100 MW job / 30 MW swing stays below L, and the uniform bound is 2.7x loose."""
    cfg = load_config(GRID)
    assert [q.id for q in cfg.agenda] == ["G-1", "G-2"]
    assert "per-harmonic" in cfg.agenda[0].question and "crosses L" in cfg.agenda[1].test
    assert all(q.benchmarks and q.test and q.pass_if and q.kill_if for q in cfg.agenda)
    assert "Sub-question G-2 (Critical load)" in cfg.spec(1).phenomenon and cfg.spec(2) == cfg.spec(0)
    for q in cfg.agenda:
        assert "ERCOT" not in q.text() and "native" in q.test
        # G-1 epoch f539c7 predicted only its thresholds (1.0, 1.25, 0.1), so no bound was ever computed
        assert "Predictions are the computed values" in q.pass_if and "not the pass or kill thresholds" in q.pass_if


def test_duplicate_agenda_ids_are_rejected(tmp_path):
    bad = tmp_path / "world-models-001.toml"
    text = WM.read_text().replace('id = "WM-2"', 'id = "WM-1"')
    bad.write_text(text)
    with pytest.raises(ValueError, match="unique"):
        load_config(bad)


def test_world_models_corpus_has_its_own_namespace_and_admission():
    assert Store(FakeTurbopuffer()).namespace_name("world-models") == "world-models"
    disc = tomllib.loads((ROOT / "config" / "discovery.toml").read_text())
    assert disc["admission"]["world-models"]["min_matches"] == 2


def test_world_models_crawl_spec_is_separate_from_the_grid_pilot():
    cfg = IngestConfig.load()
    wm, grid = cfg.spec_for("world-models"), cfg.spec_for("energy-grid")
    assert grid == cfg.pilot and wm != grid
    assert "JEPA" in wm.phrases and wm.max_core <= 5000 and wm.metadata_source == "api"


class GateStore:
    def __init__(self, have: set[str], hits: int):
        self.have, self.hits = have, hits

    async def get(self, corpus, item_id):
        return item_id if item_id in self.have else None

    async def search(self, req, *, lexical_only=False):
        return type("R", (), {"hits": list(range(min(self.hits, req.k)))})()


async def test_start_gate_needs_core_seeds_and_a_full_probe():
    cfg = load_config(WM)
    assert cfg.start_gate.min_seed_sources == 25 and cfg.start_gate.min_probe_hits == 12
    seeds = {f"{s.key}#0" for s in cfg.sources}
    assert await readiness(cfg, GateStore(set(), 50)) == (False, "0 of 25 required seed sources are in world-models")
    ok, why = await readiness(cfg, GateStore(seeds, 3))
    assert not ok and "3 of 12 hits" in why
    assert await readiness(cfg, GateStore(seeds, 50)) == (True, "")
    assert await readiness(load_config(GRID), GateStore(set(), 0)) == (True, "")


async def test_live_presets_mark_world_models_not_ready_on_an_empty_corpus(tmp_path):
    settings, rt = await make_runtime(tmp_path)
    with TestClient(create_app(settings, runtime=rt)) as c:
        got = {p["name"]: p for p in c.get("/epoch-configs", headers=H).json()}
    grid = got["grid-stability-001"]
    assert grid["ready"] is True and len(grid["phenomena"]) == 2 and "Sub-question G-1" in grid["phenomena"][0]
    wm = got["world-models-001"]
    assert wm["ready"] is False and "seed sources" in wm["ready_reason"]
    assert len(wm["phenomena"]) == 7 and "Sub-question WM-7" in wm["phenomena"][6]


def test_autonomy_rotation_keeps_grid_primary():
    rotation = AutonomyConfig.load().rotation
    assert rotation.count("grid-stability-001") == 2 and rotation.count("world-models-001") == 1
    assert {p.name for p in presets()} >= set(rotation)
