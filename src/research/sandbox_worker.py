"""Sandbox worker. Runs on the sandbox machine as an unprivileged user that holds no secrets.

One job at a time. Each run executes inside a jail:

* ``bwrap`` (Linux, the DigitalOcean sandbox droplet): ``--unshare-all`` (its own network
  namespace with no external interface), ``--clearenv``, read-only system and toolchain binds,
  one writable ``/work``, ``--die-with-parent``.
* ``sandbox-exec`` (macOS, the home machine): deny-by-default profile, ``(deny network*)``,
  reads limited to system paths, the toolchains, and the work dir; writes only to the work dir.
* ``none``: no isolation. Refused unless ``allow_unsafe`` is set; tests only.

Notebooks run as their code cells in order (``notebook_code``) under the sandbox's own Python
3.12 venv. Lean runs ``lake env lean`` against the Mathlib project baked into the image, then each
fidelity check the job asks for (``SANDBOX_COMPARATOR_CMD``, ``SANDBOX_KERNEL2_CMD``); a check whose
command is not configured is reported as skipped, never as passed.

    python -m research.sandbox_worker --root /srv/sandbox --backend bwrap
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import resource
import shlex
import shutil
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from research.sandbox import (
    CHALLENGE_FILE,
    FIDELITY_CONFIG,
    JobResult,
    JobSpec,
    LeanCheck,
    RunOutput,
    notebook_code,
)

Backend = Literal["bwrap", "sandbox-exec", "none"]
log = logging.getLogger("research.sandbox_worker")

STDOUT_LIMIT = 64_000
STDERR_LIMIT = 16_000
WORK_MOUNT = "/work"
LEAN_MOUNT = "/lean"


@dataclass(slots=True)
class WorkerConfig:
    root: Path
    backend: Backend
    python: str = sys.executable
    lean_project: Path | None = None
    elan_home: Path | None = None
    extra_ro: list[Path] = field(default_factory=list)
    mem_mb: int = 6144
    allow_unsafe: bool = False
    # Lean fidelity checks: argv templates with {work} {lean} {challenge} {solution} {config}
    # placeholders, run jailed from the Lean project. Exit 0 means the check passed.
    check_cmds: dict[LeanCheck, list[str]] = field(default_factory=dict)

    @classmethod
    def from_env(cls, root: Path, backend: Backend) -> WorkerConfig:
        def path(name: str) -> Path | None:
            value = os.environ.get(name)
            return Path(value) if value else None

        checks: dict[LeanCheck, list[str]] = {}
        for check, var in (("comparator", "SANDBOX_COMPARATOR_CMD"), ("kernel2", "SANDBOX_KERNEL2_CMD")):
            if value := os.environ.get(var):
                checks[check] = shlex.split(value)
        return cls(
            root=root,
            backend=backend,
            python=os.environ.get("SANDBOX_PYTHON", sys.executable),
            lean_project=path("SANDBOX_LEAN_PROJECT"),
            elan_home=path("SANDBOX_ELAN_HOME"),
            extra_ro=[Path(p) for p in os.environ.get("SANDBOX_EXTRA_RO", "").split(":") if p],
            mem_mb=int(os.environ.get("SANDBOX_MEM_MB", "6144")),
            check_cmds=checks,
        )

    def ro_paths(self) -> list[Path]:
        paths = [*interpreter_roots(Path(self.python)), Path(self.python).parent.parent, *self.extra_ro]
        if self.elan_home:
            paths.append(self.elan_home)
        return list(dict.fromkeys(p for p in paths if p.exists()))


def interpreter_roots(exe: Path) -> list[Path]:
    """The install root (the parent of bin/) of the interpreter and of every symlink hop to it. A uv venv
    links through a minor-version alias directory (cpython-3.12-... -> cpython-3.12.16-...), and a bwrap
    jail that binds only the resolved root cannot follow the alias."""
    roots, hop = [], exe
    for _ in range(16):
        if not hop.is_symlink():
            break
        hop = hop.parent / os.readlink(hop)
        roots.append(hop.parents[1])
    roots.append(exe.resolve().parents[1])
    return roots


def child_env(cfg: WorkerConfig, home: str) -> dict[str, str]:
    bins = [str(Path(cfg.python).parent)]
    if cfg.elan_home:
        bins.append(str(cfg.elan_home / "bin"))
    env = {
        "PATH": ":".join([*bins, "/usr/local/bin", "/usr/bin", "/bin"]),
        "HOME": home,
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "MPLBACKEND": "Agg",
    }
    if cfg.elan_home:
        env["ELAN_HOME"] = str(cfg.elan_home)
    return env


def bwrap_argv(cfg: WorkerConfig, workdir: Path, argv: list[str], *, cwd_lean: bool = False) -> list[str]:
    cmd = [
        "bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--clearenv",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind-try", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
        "--ro-bind-try", "/bin", "/bin", "--ro-bind-try", "/sbin", "/sbin",
        "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
        "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",  # noqa: S108 - a fresh tmpfs inside the jail
        # Empty mountpoints for `lake comparator`'s own bwrap, which covers these with tmpfs.
        "--dir", "/home", "--dir", "/root", "--dir", "/run/user", "--dir", "/var",
    ]
    for p in cfg.ro_paths():
        cmd += ["--ro-bind", str(p), str(p)]
    if cfg.lean_project:
        cmd += ["--ro-bind", str(cfg.lean_project), LEAN_MOUNT]
    cmd += ["--bind", str(workdir), WORK_MOUNT, "--chdir", LEAN_MOUNT if cwd_lean else WORK_MOUNT]
    for key, value in child_env(cfg, WORK_MOUNT).items():
        cmd += ["--setenv", key, value]
    return [*cmd, "--", *argv]


def sbpl_profile(cfg: WorkerConfig, workdir: Path) -> str:
    def q(p: Path | str) -> str:
        return '"' + str(Path(p).resolve()).replace('"', "") + '"'

    reads = ["/usr", "/System", "/Library", "/bin", "/sbin", "/opt/homebrew", "/private/var/db/dyld",
             "/private/etc", "/dev"]
    reads_paths = [*reads, *map(str, cfg.ro_paths()), str(workdir)]
    if cfg.lean_project:
        reads_paths.append(str(cfg.lean_project))
    read_rules = " ".join(f"(subpath {q(p)})" for p in reads_paths if Path(p).exists())
    return f"""(version 1)
(deny default)
(deny network*)
(allow process-fork)
(allow process-exec)
(allow signal (target same-sandbox))
(allow sysctl-read)
(allow mach-lookup)
(allow ipc-posix-shm)
(allow file-read-metadata)
(allow file-read* (literal "/") {read_rules})
(allow file-write* (subpath {q(workdir)}) (literal "/dev/null"))
"""


def sandbox_exec_argv(cfg: WorkerConfig, workdir: Path, argv: list[str]) -> list[str]:
    profile = workdir.parent / f"{workdir.name}.sb"
    profile.write_text(sbpl_profile(cfg, workdir))
    return ["/usr/bin/sandbox-exec", "-f", str(profile), *argv]


def _limits(cpu_s: int, mem_mb: int) -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    resource.setrlimit(resource.RLIMIT_FSIZE, (512 * 2**20, 512 * 2**20))
    if sys.platform.startswith("linux"):
        # RLIMIT_DATA, not RLIMIT_AS: Lean maps every Mathlib .olean read-only (about 5 GB of address
        # space but little memory), which RLIMIT_AS counts. RLIMIT_DATA counts heap and anonymous maps.
        resource.setrlimit(resource.RLIMIT_DATA, (mem_mb * 2**20, mem_mb * 2**20))


async def run_jailed(
    cfg: WorkerConfig, workdir: Path, argv: list[str], timeout_s: int, *, cwd_lean: bool = False
) -> RunOutput:
    match cfg.backend:
        case "bwrap":
            full, cwd = bwrap_argv(cfg, workdir, argv, cwd_lean=cwd_lean), workdir
        case "sandbox-exec":
            full = sandbox_exec_argv(cfg, workdir, argv)
            cwd = cfg.lean_project if cwd_lean and cfg.lean_project else workdir
        case "none":
            if not cfg.allow_unsafe:
                raise RuntimeError("backend 'none' has no isolation and is refused outside tests")
            full, cwd = argv, (cfg.lean_project if cwd_lean and cfg.lean_project else workdir)
        case _ as unreachable:
            assert_never(unreachable)
    proc = await asyncio.create_subprocess_exec(
        *full, cwd=cwd, env=child_env(cfg, str(workdir)), stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, start_new_session=True,
        preexec_fn=lambda: _limits(timeout_s + 5, cfg.mem_mb),
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        timed_out = False
    except TimeoutError:
        os.killpg(proc.pid, signal.SIGKILL)
        out, err = await proc.communicate()
        timed_out = True
    return RunOutput(
        exit_code=proc.returncode, timed_out=timed_out,
        stdout=out.decode(errors="replace")[-STDOUT_LIMIT:], stderr=err.decode(errors="replace")[-STDERR_LIMIT:],
    )


def assert_never(value: object) -> None:
    raise AssertionError(f"unhandled backend {value!r}")


def _paths(cfg: WorkerConfig, workdir: Path) -> tuple[str, str]:
    """(work dir, lean project) as the jailed process sees them."""
    if cfg.backend == "bwrap":
        return WORK_MOUNT, LEAN_MOUNT
    return str(workdir), str(cfg.lean_project or "")


def check_argv(template: list[str], *, work: str, lean: str, entry: str) -> list[str]:
    values = {"{work}": work, "{lean}": lean, "{challenge}": f"{work}/{CHALLENGE_FILE}",
              "{solution}": f"{work}/{entry}", "{config}": f"{work}/{FIDELITY_CONFIG}"}
    out = []
    for arg in template:
        for key, value in values.items():
            arg = arg.replace(key, value)
        out.append(arg)
    return out


async def run_check(cfg: WorkerConfig, work: Path, check: LeanCheck, job: JobSpec, work_seen: str,
                    lean_seen: str) -> RunOutput:
    template = cfg.check_cmds.get(check)
    if not template:
        return RunOutput(exit_code=None, stdout="", stderr=f"{check} is not installed on the sandbox",
                         label=check, skipped=True)
    argv = check_argv(template, work=work_seen, lean=lean_seen, entry=job.entry)
    out = await run_jailed(cfg, work, argv, job.timeout_s, cwd_lean=True)
    return out.model_copy(update={"label": check})


async def process_job(cfg: WorkerConfig, job_dir: Path) -> JobResult:
    started = time.monotonic()
    job = JobSpec.model_validate({**json.loads((job_dir / "job.json").read_text()), "files": {}})
    runs: list[RunOutput] = []
    error: str | None = None
    try:
        if job.kind == "notebook":
            code = notebook_code((job_dir / job.entry).read_text())
            for i, run in enumerate(job.runs or []):
                work = cfg.root / "work" / f"{job.id}-{i}"
                shutil.rmtree(work, ignore_errors=True)
                shutil.copytree(job_dir, work, ignore=shutil.ignore_patterns("job.json"))
                (work / "notebook.py").write_text(code)
                (work / "inputs.json").write_text(json.dumps(run.inputs))
                work_seen, _ = _paths(cfg, work)
                runs.append(await run_jailed(cfg, work, [cfg.python, f"{work_seen}/notebook.py"], job.timeout_s))
        else:
            if cfg.lean_project is None:
                raise RuntimeError("SANDBOX_LEAN_PROJECT is not configured on the sandbox")
            work = cfg.root / "work" / job.id
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(job_dir, work, ignore=shutil.ignore_patterns("job.json"))
            work_seen, lean_seen = _paths(cfg, work)
            runs.append(await run_jailed(cfg, work, ["lake", "env", "lean", f"{work_seen}/{job.entry}"],
                                         job.timeout_s, cwd_lean=True))
            for check in job.checks:
                runs.append(await run_check(cfg, work, check, job, work_seen, lean_seen))
    except Exception as exc:  # noqa: BLE001 - reported in the result file
        error = f"{type(exc).__name__}: {exc}"
    ok = error is None and bool(runs) and all(r.skipped or r.succeeded for r in runs)
    return JobResult(id=job.id, kind=job.kind, ok=ok, runs=runs, error=error, backend=cfg.backend,
                     elapsed_s=time.monotonic() - started)


def write_result(cfg: WorkerConfig, result: JobResult) -> Path:
    out = cfg.root / "outbox" / result.id
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / ".result.json"
    tmp.write_text(result.model_dump_json())
    tmp.rename(out / "result.json")
    return out / "result.json"


async def process_next(cfg: WorkerConfig) -> JobResult | None:
    inbox = cfg.root / "inbox"
    if not inbox.exists():
        return None
    pending = sorted((p for p in inbox.iterdir() if p.is_dir() and not p.name.startswith(".")),
                     key=lambda p: p.stat().st_mtime)
    if not pending:
        return None
    job_dir = pending[0]
    result = await process_job(cfg, job_dir)
    write_result(cfg, result)
    done = cfg.root / "done"
    done.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(done / job_dir.name, ignore_errors=True)
    job_dir.rename(done / job_dir.name)
    shutil.rmtree(cfg.root / "work", ignore_errors=True)
    return result


async def serve(cfg: WorkerConfig, poll_s: float = 1.0) -> None:
    log.info("sandbox worker on %s with backend %s", cfg.root, cfg.backend)
    while True:
        result = await process_next(cfg)
        if result is None:
            await asyncio.sleep(poll_s)
        else:
            log.info("job %s kind=%s ok=%s %.1fs", result.id, result.kind, result.ok, result.elapsed_s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--backend", choices=["bwrap", "sandbox-exec"], required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(serve(WorkerConfig.from_env(args.root, args.backend)))


if __name__ == "__main__":
    main()
