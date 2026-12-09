"""The jailed Lean fidelity wrapper (sandbox/lean/checks/fidelity.py) and how the sandbox unit wires it.
The Lean toolchain is not needed: these cover the parts that decide pass or fail."""

import importlib.util
import json
import plistlib
import shlex
import subprocess
from pathlib import Path

from research.sandbox_worker import check_argv

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "sandbox" / "lean" / "checks" / "fidelity.py"
_spec = importlib.util.spec_from_file_location("lean_fidelity", SCRIPT)
assert _spec and _spec.loader
fidelity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fidelity)


def test_declaration_names_from_an_export(tmp_path):
    lines = [
        {"meta": {"format": {"version": "3.1.0"}}},
        {"in": 1, "str": {"pre": 0, "str": "Nat"}},
        {"in": 2, "str": {"pre": 1, "str": "add"}},
        {"in": 3, "str": {"pre": 0, "str": "two_add_two"}},
        {"in": 4, "str": {"pre": 0, "str": "_private"}},
        {"in": 5, "num": {"pre": 4, "i": 0}},
        {"in": 6, "str": {"pre": 0, "str": "propext"}},
        {"inductive": {"types": [{"name": 1}], "ctors": [], "recs": []}},
        {"def": {"name": 2}},
        {"thm": {"name": 3}},
        {"thm": {"name": 5}},
        {"axiom": {"name": 6}},
        {"app": {"fn": 1, "arg": 2}, "ie": 7},
    ]
    export = tmp_path / "x.ndjson"
    export.write_text("\n".join(json.dumps(line) for line in lines))
    assert fidelity.decl_names(export) == ["Nat", "Nat.add", "two_add_two", "_private.0", "propext"]


def test_nanoda_needs_a_nonzero_count():
    ok = "Checked 584 declarations with no typechecker errors, 1 pretty printer errors: [...]"
    assert fidelity.nanoda_accepted(0, ok)
    assert not fidelity.nanoda_accepted(0, "Checked 0 declarations with no typechecker errors")
    assert not fidelity.nanoda_accepted(101, ok)
    assert not fidelity.nanoda_accepted(0, 'Error: export file declares unpermitted axiom "sorryAx"')


def test_missing_constant_pattern():
    assert fidelity._MISSING.search("error: Const not found in challenge: 'Classical.choice'").group(1) == \
        "Classical.choice"
    assert fidelity._MISSING.search("error: Const not found in solution 'semiOutParam'").group(1) == "semiOutParam"


def test_sandbox_units_point_both_checks_at_the_wrapper():
    plist = plistlib.loads((ROOT / "deploy/home/launchd/com.alphainertia.research.sandbox.plist").read_bytes())
    env = plist["EnvironmentVariables"]
    unit = (ROOT / "deploy/home/systemd-user/research-sandbox.service").read_text()
    for var, mode in (("SANDBOX_COMPARATOR_CMD", "comparator"), ("SANDBOX_KERNEL2_CMD", "kernel2")):
        argv = check_argv(shlex.split(env[var]), work="/work", lean="/lean", entry="Solution.lean")
        assert argv == ["@SANDBOX_VENV@/bin/python", "/lean/checks/fidelity.py", mode, "/work"]
        assert f"{var}={env[var]}" in unit
    assert (ROOT / "sandbox/lean/checks/fidelity.py").is_file()
    assert plist["ProcessType"] == "Standard"  # Background I/O throttling makes Mathlib checks time out


def test_droplet_sandbox_unit_keeps_the_comparators_own_sandbox():
    unit = (ROOT / "deploy/digitalocean/systemd/research-sandbox-worker.service").read_text()
    env = dict(line.removeprefix('Environment="').rstrip('"').split("=", 1)
               for line in unit.splitlines() if line.startswith('Environment="SANDBOX_'))
    py = "/srv/sandbox/venv/bin/python"
    assert check_argv(shlex.split(env["SANDBOX_COMPARATOR_CMD"]), work="/work", lean="/lean", entry="S.lean") == \
        [py, "/lean/checks/fidelity.py", "comparator", "/work", "--sandboxed"]
    assert check_argv(shlex.split(env["SANDBOX_KERNEL2_CMD"]), work="/work", lean="/lean", entry="S.lean") == \
        [py, "/lean/checks/fidelity.py", "kernel2", "/work"]


def test_sandboxed_flag_drops_the_no_sandbox_override(tmp_path, monkeypatch):
    calls = []

    class FakeToolchain:
        def __init__(self, work):
            pass

        def compile(self, module):
            pass

        def export(self, module, names, dest):
            dest.write_text("")

        def run(self, tool, *args):
            calls.append(args)
            return subprocess.CompletedProcess(args, 0, "ok", "")

    monkeypatch.setattr(fidelity, "Toolchain", FakeToolchain)
    cfg = {"theorem_names": ["t"], "permitted_axioms": []}
    assert fidelity.comparator(tmp_path, cfg, sandboxed=True) == 0
    assert fidelity.comparator(tmp_path, cfg) == 0
    assert "--inadvisably-no-sandbox" not in calls[0] and "--inadvisably-no-sandbox" in calls[1]
