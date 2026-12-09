"""Sandbox job files. The service never starts a kernel or Lean itself.

It writes a job directory (``job.json`` plus files) into the sandbox inbox and reads
``result.json`` from the outbox. The worker on the sandbox machine (``sandbox_worker.py``) runs
each job in a jail with an empty environment, no network, a read-only root, and one writable
work directory. Transports: a shared local directory (same host, separate user) or SSH to the
sandbox droplet. Neither passes any secret: SSH children get an explicit minimal environment.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import tempfile
import time
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, Field

JobKind = Literal["notebook", "lean"]
LeanCheck = Literal["comparator", "kernel2"]
CHALLENGE_FILE = "Challenge.lean"  # lean jobs: the runner's copy of the locked statement
FIDELITY_CONFIG = "fidelity.json"  # lean jobs: theorem names and permitted axioms for the comparator


class NotebookRun(BaseModel):
    inputs: dict[str, float]


class JobSpec(BaseModel):
    id: str = Field(default_factory=lambda: secrets.token_hex(8), pattern=r"^[a-f0-9]{8,32}$")
    kind: JobKind
    files: dict[str, str]  # relative filename -> text content
    runs: list[NotebookRun] = Field(default_factory=list)  # notebook: one execution per inputs set
    entry: str  # notebook: the .ipynb file; lean: the .lean file
    timeout_s: int = Field(default=600, ge=1, le=3600)
    # lean: fidelity checks run after `lake env lean`, each by the command installed on the sandbox
    checks: list[LeanCheck] = Field(default_factory=list)


class RunOutput(BaseModel):
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    label: str = ""  # lean: "", "comparator", or "kernel2"
    skipped: bool = False  # the check's tool is not installed on the sandbox

    @property
    def succeeded(self) -> bool:
        return not self.skipped and self.exit_code == 0 and not self.timed_out


class JobResult(BaseModel):
    id: str
    kind: JobKind
    ok: bool
    runs: list[RunOutput]
    error: str | None = None
    backend: str
    elapsed_s: float


class SandboxError(RuntimeError):
    pass


class JobTransport(Protocol):
    async def submit(self, job: JobSpec) -> None: ...
    async def fetch(self, job_id: str) -> JobResult | None: ...


def write_job_dir(root: Path, job: JobSpec) -> Path:
    """Write atomically: build in a temp dir, then rename into ``inbox/``."""
    inbox = root / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{job.id}-", dir=inbox))
    for rel, text in job.files.items():
        target = (tmp / rel).resolve()
        if tmp.resolve() not in target.parents:
            raise SandboxError(f"job file escapes the job directory: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    (tmp / "job.json").write_text(job.model_dump_json(exclude={"files"}))
    final = inbox / job.id
    tmp.rename(final)
    return final


class LocalDirTransport:
    """Inbox/outbox on a directory both the service and the worker can reach."""

    def __init__(self, root: Path) -> None:
        self.root = root

    async def submit(self, job: JobSpec) -> None:
        await asyncio.to_thread(write_job_dir, self.root, job)

    async def fetch(self, job_id: str) -> JobResult | None:
        path = self.root / "outbox" / job_id / "result.json"
        if not path.exists():
            return None
        return JobResult.model_validate_json(path.read_text())


MINIMAL_ENV = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "C.UTF-8"}


class SshTransport:
    """Copies job dirs to the sandbox droplet over SSH and polls for the result.

    The ssh child gets only PATH, LANG, HOME, and the agent socket (if any), never the service env.
    """

    def __init__(self, host: str, remote_root: str, *, identity: str | None = None, staging: Path) -> None:
        self.host = host
        self.remote_root = remote_root.rstrip("/")
        self.identity = identity
        self.staging = staging

    def _env(self) -> dict[str, str]:
        env = dict(MINIMAL_ENV, HOME=os.environ.get("HOME", "/root"))
        if sock := os.environ.get("SSH_AUTH_SOCK"):
            env["SSH_AUTH_SOCK"] = sock
        return env

    def _ssh_base(self) -> list[str]:
        base = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes"]
        return base + (["-i", self.identity] if self.identity else [])

    async def _run(self, *argv: str) -> tuple[int, bytes]:
        proc = await asyncio.create_subprocess_exec(
            *argv, env=self._env(), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
        )
        out, _ = await proc.communicate()
        return proc.returncode or 0, out

    async def submit(self, job: JobSpec) -> None:
        local = await asyncio.to_thread(write_job_dir, self.staging, job)
        dest = f"{self.host}:{self.remote_root}/inbox/.{job.id}.part"
        code, out = await self._run("scp", *self._ssh_base(), "-r", "-q", str(local), dest)
        if code:
            raise SandboxError(f"scp failed: {out[-500:].decode(errors='replace')}")
        code, out = await self._run(
            "ssh", *self._ssh_base(), self.host,
            f"mv {self.remote_root}/inbox/.{job.id}.part {self.remote_root}/inbox/{job.id}",
        )
        shutil.rmtree(local, ignore_errors=True)
        if code:
            raise SandboxError(f"ssh mv failed: {out[-500:].decode(errors='replace')}")

    async def fetch(self, job_id: str) -> JobResult | None:
        code, out = await self._run(
            "ssh", *self._ssh_base(), self.host, f"cat {self.remote_root}/outbox/{job_id}/result.json"
        )
        if code:
            return None
        return JobResult.model_validate_json(out)


class SandboxClient:
    def __init__(self, transport: JobTransport, *, poll_s: float = 1.0) -> None:
        self.transport = transport
        self.poll_s = poll_s

    async def run(self, job: JobSpec) -> JobResult:
        await self.transport.submit(job)
        deadline = time.monotonic() + job.timeout_s * max(1, len(job.runs), 1 + len(job.checks)) + 120
        while time.monotonic() < deadline:
            result = await self.transport.fetch(job.id)
            if result is not None:
                return result
            await asyncio.sleep(self.poll_s)
        raise SandboxError(f"job {job.id} produced no result before the deadline")


def notebook_json(cells: list[str]) -> str:
    """A minimal nbformat-4 notebook with one code cell per source string."""
    return json.dumps({
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}
            for src in cells
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }, indent=1)


def notebook_code(notebook: str) -> str:
    """Code cells in order, as one script. The worker executes this, not a Jupyter kernel."""
    nb = json.loads(notebook)
    cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    return "\n\n".join("".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in cells)
