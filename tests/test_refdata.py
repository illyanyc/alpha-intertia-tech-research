import json
import sys
import tomllib

import numpy as np
import pytest

from fakes import FakeTurbopuffer, unit
from research.agents.modeling import blind_task
from research.epoch_configs import EPOCHS_DIR
from research.gates import SandboxGates
from research.models import InputParam, MechanismCard
from research.prompting import PromptContext, assemble, assemble_within
from research.refdata import catalog_for, job_files_for, pack_for
from research.sandbox import JobSpec, NotebookRun, notebook_json
from research.seed_ingest import ingest_config, pack_config, read_markdown
from research.store import Store
from test_gates import CannedLean, deps_with
from test_sandbox import unsafe_client

PACK = pack_for("energy-grid")
sys.path.insert(0, str(PACK.root))
import gridbench as gb  # noqa: E402 - the pack's package, importable once its root is on the path


def test_pack_exists_only_for_energy_grid():
    assert PACK is not None and PACK.package == "gridbench"
    assert pack_for("negative-energy") is None and catalog_for("quantum") is None and catalog_for(None) is None
    assert "gb.load_case" in PACK.catalog and "0.036 Hz" in PACK.catalog


def test_every_source_has_a_license_and_every_value_names_a_known_source():
    sources = {s.key: s for s in PACK.sources()}
    assert len(sources) == len(PACK.sources())
    for s in sources.values():
        assert s.license and s.url, s.key
        if s.path:
            assert (PACK.root / s.path).exists(), s.path
    cited: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            cited.update(node.get("sources", []))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    for name in ("limits", "modes", "loads"):
        walk(json.loads((PACK.root / "gridbench" / "data" / f"{name}.json").read_text()))
    cited.update(gb.load_case(c)["source_key"] for c in gb.cases())
    assert cited and cited <= set(sources), cited - set(sources)
    assert set(gb.sources()) == set(sources)


def test_default_limit_is_declared_with_sources():
    lim = gb.default_limit()
    assert lim["value"] == 0.036 and lim["unit"] == "Hz" and lim["sources"]
    assert {a["name"] for a in gb.limits()["alternates"]} >= {"L_load_peak_to_peak_ATC", "L_load_IESO", "zeta_min"}


def test_kundur_power_flow_reproduces_the_textbook_operating_point():
    pf = gb.power_flow(gb.load_case("kundur_two_area"))
    pg = pf.sg.real[[0, 1, 2, 3]] * 100
    assert pg[2] == pytest.approx(719.1, abs=1.0)  # G3, the swing unit
    assert pf.sg.imag[[0, 1, 2, 3]] * 100 == pytest.approx([185.0, 234.6, 176.0, 202.1], abs=1.0)


def test_kundur_classical_modes_are_one_inter_area_and_two_local():
    model = gb.classical_model(gb.load_case("kundur_two_area"), forced_bus=7)
    modes = gb.modes(model)
    assert len(modes) == 3
    inter, local = modes[0], modes[1:]
    assert 0.45 < inter["freq_hz"] < 0.65 and all(1.0 < m["freq_hz"] < 1.3 for m in local)
    # inter-area: area 1 (G1, G2) against area 2 (G3, G4)
    shape = inter["speed_shape"]
    assert min(shape["gen@3"], shape["gen@4"]) > shape["gen@1"] * 0.5


def test_declared_damping_ratio_and_frequency_response():
    case = gb.load_case("kundur_two_area")
    model = gb.classical_model(case, forced_bus=7, zeta=0.05)
    assert gb.modes(model)[0]["damping_ratio"] == pytest.approx(0.05, rel=0.05)
    peak = gb.peak_gain(model, (0.1, 2.0), "bus_frequency")
    assert 0.4 < peak["peak_freq_hz"] < 0.65 and 0 < peak["peak"] < 10
    g, labels = gb.frequency_response(model, [0.2, 0.5], "gen_frequency")
    assert g.shape == (2, 4) and np.all(np.isfinite(g)) and labels[0] == "gen@1"
    a, b, c, d = gb.state_space(model, "gen_frequency")
    assert a.shape == (8, 8) and b.shape == (8, 1) and c.shape == (4, 8) and d.shape == (4, 1)
    assert np.max(np.linalg.eigvals(a).real) < 1e-6
    with pytest.raises(ValueError):
        gb.state_space(model, "bus_frequency")


@pytest.mark.parametrize(("name", "bus", "n_modes"), [("ieee9", 5, 2), ("ieee14", 9, 4), ("ieee39", 16, 9)])
def test_benchmark_cases_linearize(name, bus, n_modes):
    model = gb.classical_model(gb.load_case(name), forced_bus=bus)
    modes = gb.modes(model)
    assert len(modes) == n_modes and all(0.3 < m["freq_hz"] < 3.0 for m in modes)


def test_load_profile_and_harmonics():
    t, p = gb.training_profile(20.0, 0.01, 100.0, f0_hz=1.0, r_tr=0.6, stochastic=False)
    assert p.max() == pytest.approx(100.0) and p.min() == pytest.approx(70.0)  # mean down-phase reduction 0.3
    freqs, amp = gb.spectrum(p, 0.01)
    assert freqs[amp.argmax()] == pytest.approx(1.0, abs=0.06)
    h = gb.trapezoid_harmonics(30.0, 1.0, duty=0.5, rise_s=0.0, n_harmonics=4)
    assert h[0]["amplitude_mw"] == pytest.approx(60.0 / np.pi) and h[1]["amplitude_mw"] == pytest.approx(0.0, abs=1e-9)
    _, noisy = gb.training_profile(10.0, 0.01, 100.0, seed=3)
    assert 50 < noisy.mean() < 100


def test_job_files_ship_the_package_and_its_data():
    files = job_files_for("energy-grid")
    assert "gridbench/__init__.py" in files and "gridbench/data/cases/ieee39.json" in files
    assert "gridbench/data/sources.toml" in files and not any("__pycache__" in f for f in files)
    assert job_files_for("negative-energy") == {}


async def test_package_imports_inside_a_sandbox_job(tmp_path):
    nb = notebook_json(["import json\nimport gridbench as gb\ninputs = json.load(open('inputs.json'))",
                        "m = gb.classical_model(gb.load_case('kundur_two_area'), forced_bus=7, zeta=inputs['zeta'])\n"
                        "print(json.dumps({'f_inter_hz': gb.modes(m)[0]['freq_hz']}))"])
    res = await unsafe_client(tmp_path).run(JobSpec(kind="notebook", entry="m.ipynb",
                                                    files={**job_files_for("energy-grid"), "m.ipynb": nb},
                                                    runs=[NotebookRun(inputs={"zeta": 0.05})], timeout_s=60))
    assert res.ok, res.runs[0].stderr if res.runs else res.error
    assert 0.45 < json.loads(res.runs[0].stdout.strip().splitlines()[-1])["f_inter_hz"] < 0.65


def grid_card(prediction: float) -> MechanismCard:
    return MechanismCard(
        corpus="energy-grid", phenomenon="p", refused=False, statement="Kundur two-area, load at bus 7", steps=[],
        constraints=[], supported_by=[], ruled_out_by=[], falsifier="f", math_claims=[],
        inputs=[InputParam(name="swing_mw", unit="MW", value=30.0, source_hit_ids=["gridbench-ai-load-models#0"]),
                InputParam(name="zeta", unit="1", value=0.05, source_hit_ids=["gridbench-oscillation-modes#3"])],
        predictions={"peak_bus_freq_hz": prediction}, prediction_units={"peak_bus_freq_hz": "Hz"}, confidence="low")


GRID_CELLS = [
    "import json\nimport gridbench as gb\ninputs = json.load(open('inputs.json'))",
    "m = gb.classical_model(gb.load_case('kundur_two_area'), forced_bus=7, zeta=inputs['zeta'])\n"
    "pk = gb.peak_gain(m, (0.1, 2.0), 'bus_frequency')\n"
    "print(json.dumps({'peak_bus_freq_hz': pk['peak'] * gb.mw_to_pu(inputs['swing_mw'] / 2)}))",
]


async def test_model_gate_ships_the_pack_and_names_it_to_the_modeler(tmp_path):
    model = gb.classical_model(gb.load_case("kundur_two_area"), forced_bus=7, zeta=0.05)
    predicted = gb.peak_gain(model, (0.1, 2.0), "bus_frequency")["peak"] * 0.15
    seen = []

    def respond(role, system, user):
        assert role == "modeling"
        seen.append(user)
        return {"library": "numpy-scipy", "cells": GRID_CELLS}

    deps, _ = await deps_with(tmp_path, respond)
    sandbox = CannedLean(unsafe_client(tmp_path), "")
    run = await SandboxGates(sandbox, tmp_path / "nb").model(deps, grid_card(predicted))
    assert run.matched, run.log_excerpt
    assert "gridbench" in seen[0] and str(predicted) not in seen[0]
    assert "gridbench/data/cases/kundur_two_area.json" in sandbox.jobs[0].files
    assert blind_task(grid_card(predicted)).reference_data == PACK.catalog


def test_the_modeler_gets_the_method_with_predicted_numbers_hidden():
    """Epoch c28808: told only the name fundamental_amplitude_max_MW, the notebook computed the largest
    admissible fundamental (L / gain = 147 MW) where the card meant the load's first harmonic c_1 (18.86 MW)."""
    card = grid_card(18.86).model_copy(update={
        "predictions": {"fundamental_amplitude_max_MW": 18.86, "amplitude_limit_L_Hz": 0.036},
        "prediction_units": {"fundamental_amplitude_max_MW": "MW", "amplitude_limit_L_Hz": "Hz"},
        "inputs": [*grid_card(0).inputs,
                   InputParam(name="amplitude_limit_L", unit="Hz", value=0.036, source_hit_ids=["x#0"])],
        "steps": ["Amplitudes are c_n = 2 A d |sinc(n d)| with A = 30 MW; the fundamental c_1 = 18.9 MW.",
                  "The limit is L = 0.036 Hz."],
    })
    task = blind_task(card)
    assert task.method[0] == ("Amplitudes are c_n = 2 A d |sinc(n d)| with A = 30 MW; "
                              "the fundamental c_1 = [hidden] MW.")
    assert task.method[1] == "The limit is L = 0.036 Hz."  # an input the notebook is given anyway
    assert "18.86" not in task.model_dump_json() and "18.9" not in task.model_dump_json()


def test_reference_catalog_reaches_prompts_and_is_dropped_first():
    ctx = PromptContext(corpus="energy-grid", phenomenon="p", reference=catalog_for("energy-grid"))
    full = assemble("solver", ctx)
    assert "Reference data for this corpus" in full and "This list is not evidence" in full
    trimmed = assemble_within("solver", ctx, lambda s: len(s) < len(full) - 200)
    assert "Reference data for this corpus" not in trimmed
    assert "Reference data" not in assemble("solver", PromptContext(corpus="quantum", phenomenon="p"))


async def test_agent_context_carries_the_catalog(tmp_path):
    deps, _ = await deps_with(tmp_path, lambda *a: {})
    assert (await deps.context("energy-grid", "p")).reference == PACK.catalog
    assert (await deps.context("negative-energy", "p")).reference is None


def test_data_cards_split_into_sections():
    src = next(s for s in pack_config("energy-grid").sources if s.key == "gridbench-kundur-two-area")
    doc = read_markdown(src)
    assert len(doc.pages) == 5 and doc.pages[0].text.startswith("## What it is")
    assert "H = 6.5 s" in " ".join(p.text for p in doc.pages)


class EmbedAll:
    async def embed_documents(self, texts):
        return [unit(i) for i, _ in enumerate(texts)]


async def test_pack_ingest_writes_licensed_rows_and_records_the_manifest():
    cfg = pack_config("energy-grid")
    assert all(s.license for s in cfg.sources)
    tp = FakeTurbopuffer()
    store = Store(tp)
    recorded = []

    async def listener(req):
        recorded.append(req.source_key)

    store.add_upsert_listener(listener)
    only = {"gridbench-kundur-two-area", "gridbench-amplitude-limit"}
    reports = await ingest_config(cfg, None, EmbedAll(), store, only)  # local files need no HTTP
    assert [r.ok for r in reports] == [True, True] and sorted(recorded) == sorted(only)
    row = tp.namespace("energy-grid").rows["gridbench-amplitude-limit#0"]
    assert row["license"].startswith("CC-BY-4.0") and row["content_hash"] and row["source"].startswith("repo:")
    assert row["url"].startswith("https://github.com/illyanyc/alpha-intertia-tech-research/blob/main/")


def test_epoch_config_points_at_the_pack():
    cfg = tomllib.loads((EPOCHS_DIR / "grid-stability-001.toml").read_text())
    assert "gridbench" in json.dumps(cfg["modeling"])
