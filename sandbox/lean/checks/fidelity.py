"""Lean statement-fidelity checks, run by the sandbox worker inside its no-network jail.

    python fidelity.py comparator WORK   # the solution's theorem states exactly the Challenge's theorem
    python fidelity.py kernel2 WORK      # nanoda (an independent kernel) accepts the solution's theorem

WORK holds the runner-written Challenge.lean and fidelity.json and the prover's Solution.lean. The
current directory is the Mathlib project (read-only); only WORK is writable. Both checks use the
Lean toolchain's own tools (`lean`, `leanexport`, `lake comparator`, `nanoda_bin`), so the export
format always matches the compiler.

Challenge is compiled and exported before Solution is compiled. Exports are restricted to the named
theorems' dependency closure (a whole-Mathlib export is several GB). The comparator needs the same
constants on both sides, so both exports share one name list: the solution's closure, a seed of
kernel built-ins, and any constant the comparator reports missing (bounded rounds). `lake comparator`
runs with `--inadvisably-no-sandbox` because its sandbox is bwrap (Linux only); the worker's jail
(sandbox-exec on macOS, bwrap on Linux) is the sandbox. With `--sandboxed` (the DigitalOcean sandbox
droplet) the comparator also runs its own bwrap sandbox, nested inside the worker's jail.
Exit 0 = passed, anything else = failed.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

# Constants `lake comparator` looks up whether or not the proof uses them (kernel extensions, builtins).
BUILTINS = ("semiOutParam", "outParam", "optParam", "autoParam", "eagerReduce", "String", "String.mk",
            "String.ofList", "Char", "Char.ofNat", "Nat", "Nat.add", "Nat.sub", "Nat.mul", "Nat.div",
            "Nat.mod", "Nat.gcd", "Nat.beq", "Nat.ble", "Nat.pow", "Nat.log2", "Nat.land", "Nat.lor",
            "Nat.xor", "Nat.shiftLeft", "Nat.shiftRight", "Bool", "Eq", "Quot")
MAX_ROUNDS = 12
_MISSING = re.compile(r"not found in (?:challenge|solution):? '([^']+)'")
_CHECKED = re.compile(r"Checked (\d+) declarations with no typechecker errors")


def run(argv: list[str], **kw) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, check=False, **kw)  # noqa: S603 - fixed toolchain binaries


class Toolchain:
    """The project's `lake env`, with WORK appended to LEAN_PATH so Challenge and Solution resolve."""

    def __init__(self, work: Path) -> None:
        out = run(["lake", "env", "env", "-0"])
        if out.returncode != 0:
            sys.exit(f"lake env failed: {out.stderr[-500:]}")
        self.env = dict(item.split("=", 1) for item in out.stdout.split("\0") if "=" in item)
        self.env["LEAN_PATH"] = f"{self.env.get('LEAN_PATH', '')}:{work}"
        self.env["TMPDIR"] = str(work)  # the jail can write only inside WORK
        self.bin = Path(self.env["LAKE_HOME"]) / "bin"
        self.work = work

    def run(self, tool: str, *args: str) -> subprocess.CompletedProcess[str]:
        return run([str(self.bin / tool), *args], env=self.env)

    def compile(self, module: str) -> None:
        olean = self.work / f"{module}.olean"
        if olean.exists():
            return
        out = self.run("lean", f"--root={self.work}", "-o", str(olean), str(self.work / f"{module}.lean"))
        if out.returncode != 0 or not olean.exists():
            sys.exit(f"compiling {module} failed: {(out.stdout + out.stderr)[-800:]}")

    def export(self, module: str, names: list[str], dest: Path) -> None:
        out = self.run("leanexport", module, "--", *names)
        if out.returncode != 0 or not out.stdout.strip() or "PANIC" in out.stderr:
            sys.exit(f"exporting {module} failed: {out.stderr[-800:]}")
        dest.write_text(out.stdout)


def decl_names(export_file: Path) -> list[str]:
    """Top-level declaration names in an NDJSON export (names are interned as {"in": i, ...})."""
    parts: dict[int, tuple[int, str]] = {}
    found: list[str] = []

    def full(i: int) -> str:
        out = []
        while i:
            pre, comp = parts[i]
            out.append(comp)
            i = pre
        return ".".join(reversed(out))

    for line in export_file.read_text().splitlines():
        o = json.loads(line)
        if "in" in o:
            if "str" in o:
                parts[o["in"]] = (o["str"]["pre"], o["str"]["str"])
            elif "num" in o:
                parts[o["in"]] = (o["num"]["pre"], str(o["num"]["i"]))
            continue
        for kind in ("def", "thm", "axiom", "opaque", "quot"):
            if kind in o:
                found.append(full(o[kind]["name"]))
        if "inductive" in o:
            found += [full(t["name"]) for t in o["inductive"].get("types", [])]
    return list(dict.fromkeys(n for n in found if n))


def comparator(work: Path, cfg: dict, *, sandboxed: bool = False) -> int:
    lean = Toolchain(work)
    no_sandbox = [] if sandboxed else ["--inadvisably-no-sandbox"]
    base = [*cfg["theorem_names"], *cfg["permitted_axioms"]]
    fid = work / ".fidelity"
    fid.mkdir(exist_ok=True)
    lean.compile("Challenge")
    lean.export("Challenge", base, fid / "challenge0.ndjson")
    lean.compile("Solution")
    lean.export("Solution", base, fid / "solution0.ndjson")
    names = list(dict.fromkeys([*base, *BUILTINS, *decl_names(fid / "solution0.ndjson")]))
    challenge, solution = fid / "challenge.ndjson", fid / "solution.ndjson"
    log = ""
    for _ in range(MAX_ROUNDS):
        lean.export("Challenge", names, challenge)
        lean.export("Solution", names, solution)
        out = lean.run("lake", "comparator", f"--config={work / 'fidelity.json'}",
                       f"--challenge-from-export={challenge}", f"--solution-from-export={solution}",
                       *no_sandbox)
        log = (out.stdout + out.stderr).replace("WARNING: Sandbox disabled, this run is not trustworthy.\n", "")
        missing = _MISSING.search(log)
        if out.returncode == 0 or missing is None or missing.group(1) in names:
            print(log.strip())
            return 0 if out.returncode == 0 else 1
        names.append(missing.group(1))
    print(f"comparator: constants still missing after {MAX_ROUNDS} rounds\n{log.strip()}")
    return 1


def kernel2(work: Path, cfg: dict) -> int:
    lean = Toolchain(work)
    fid = work / ".fidelity"
    fid.mkdir(exist_ok=True)
    lean.compile("Solution")
    dump = fid / "kernel2.ndjson"
    lean.export("Solution", [*cfg["theorem_names"], *cfg["permitted_axioms"]], dump)
    nanoda_cfg = fid / "nanoda.json"
    nanoda_cfg.write_text(json.dumps({
        "export_file_path": str(dump), "use_stdin": False, "permitted_axioms": cfg["permitted_axioms"],
        "unpermitted_axiom_hard_error": True, "nat_extension": True, "string_extension": True,
        "print_success_message": True,
    }))
    out = lean.run("nanoda_bin", str(nanoda_cfg))
    log = (out.stdout + out.stderr).strip()
    print(log[-2000:])
    return 0 if nanoda_accepted(out.returncode, log) else 1


def nanoda_accepted(returncode: int, log: str) -> bool:
    """nanoda exits 0 after checking an empty or unreadable export, so a count of zero is a failure."""
    checked = _CHECKED.search(log)
    return returncode == 0 and checked is not None and int(checked.group(1)) > 0


def main() -> int:
    args = sys.argv[1:]
    sandboxed = args[-1:] == ["--sandboxed"]
    if sandboxed:
        args = args[:-1]
    if len(args) != 2 or args[0] not in ("comparator", "kernel2"):
        sys.exit("usage: fidelity.py comparator|kernel2 WORK [--sandboxed]")
    work = Path(args[1])
    cfg = json.loads((work / "fidelity.json").read_text())
    return comparator(work, cfg, sandboxed=sandboxed) if args[0] == "comparator" else kernel2(work, cfg)


if __name__ == "__main__":
    sys.exit(main())
