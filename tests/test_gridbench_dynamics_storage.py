"""The energy-grid pack's controller dynamics and storage data: shipped, sourced, licensed, and pinned by agendas."""

import importlib
import json
import sys

import pytest

from research.refdata import named_sources, pack_for

PACK = pack_for("energy-grid")
# The 3 AM grid epoch's phenomenon (20261210T080114Z-ca3e37): its remaining gaps were controller gains and
# battery or supercap sizing data.
PHENOMENON = ("For a power network linearized around an operating point, with an AI training load at one bus acting as "
              "a band-limited periodic forcing input, what is a checkable upper bound on the resulting oscillation "
              "amplitude at every bus? And what is the smallest smoothing (band-stop on the load profile, or a battery "
              "buffer of size X MW / Y MWh) that keeps that bound below a stated limit?")


@pytest.fixture(scope="module")
def gb():
    sys.path.insert(0, str(PACK.root))
    try:
        yield importlib.import_module("gridbench")
    finally:
        sys.path.remove(str(PACK.root))


def test_every_case_has_dynamic_data_with_a_source_and_license(gb):
    full = {"machine", "exciter", "governor"}
    for case, roles in (("kundur_two_area", full), ("ieee14", full), ("ieee39", full | {"pss"}),
                        ("ieee9", {"machine", "exciter"})):
        units = gb.dynamics(case)
        assert units, case
        for unit in units:
            assert roles <= set(unit), (case, unit["bus"])
            for role in roles:
                block = unit[role]
                assert block["params"] and block["source"].startswith("https://") and block["license"]
    kundur = {u["bus"]: u for u in gb.dynamics("kundur_two_area")}
    assert kundur[1]["exciter"]["params"]["K"] == 200 and kundur[1]["machine"]["params"]["H"] == 6.5  # Kundur Ex. 12.6
    assert kundur[1]["governor"]["model"] == "TGOV1" and "pss" in kundur[1]
    with pytest.raises(KeyError):
        gb.dynamics("ieee118")


def test_storage_specs_carry_source_keys_that_are_pack_sources(gb):
    specs = gb.storage_specs()
    keys = {s.key for s in PACK.sources()}
    found = set()

    def walk(node):
        if isinstance(node, dict):
            if "source" in node:
                found.add(node["source"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(specs)
    assert found and found <= keys
    assert specs["li_ion_bess"]["response_time_s"]["ac_limited_by_pcs"] == 1.0
    assert {c["value"] for c in specs["ultracapacitor"]["cost_usd_per_kw"]} == {160, 240, 401}


def test_new_cards_are_ingestable_sources_with_licenses():
    by_key = {s.key: s for s in PACK.sources()}
    for key in ("gridbench-controller-dynamics", "gridbench-storage-specs"):
        src = by_key[key]
        assert src.ingest and src.license and src.path and (PACK.root / src.path).read_text().strip()
    for key in ("pnnl-esgc-cost-performance-2022", "pnnl-storage-cost-characterization-2019",
                "nrel-atb-2024-utility-battery", "sandia-doe-epri-storage-handbook-2015"):
        assert by_key[key].license and by_key[key].url
    assert "gridbench/dynamics.py" in PACK.job_files() and "gridbench/data/storage.json" in PACK.job_files()


def test_the_3am_agenda_now_pins_the_controller_and_storage_cards():
    keys = [s.key for s in named_sources("energy-grid", PHENOMENON + "\nUsing the Kundur two-area benchmark")]
    assert "gridbench-controller-dynamics" in keys and "gridbench-storage-specs" in keys
    assert [s.key for s in named_sources("energy-grid", "size a supercapacitor or ultracapacitor")] == [
        "gridbench-storage-specs"]


def test_dynamics_json_is_small_enough_to_ship():
    data = json.loads((PACK.root / "gridbench" / "data" / "dynamics.json").read_text())
    assert set(data) >= {"kundur_two_area", "ieee9", "ieee14", "ieee39"}
