from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fakes import FakeTurbopuffer
from research.agents.modeling import NotebookDraft
from research.api import create_app
from research.epoch_configs import load_all, load_config, presets
from research.prompting import PromptLibrary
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
