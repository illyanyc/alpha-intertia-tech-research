import json
import sys
from pathlib import Path

import pytest

from research.sandbox import (
    JobSpec,
    LocalDirTransport,
    NotebookRun,
    SandboxClient,
    SandboxError,
    notebook_code,
    notebook_json,
    write_job_dir,
)
from research.sandbox_worker import WorkerConfig, bwrap_argv, process_next, sbpl_profile


class InlineWorkerTransport(LocalDirTransport):
    """Local inbox/outbox with the worker run inline on fetch (backend 'none', tests only)."""

    def __init__(self, root: Path, cfg: WorkerConfig) -> None:
        super().__init__(root)
        self.cfg = cfg

    async def fetch(self, job_id: str):
        if (result := await super().fetch(job_id)) is None:
            await process_next(self.cfg)
            result = await super().fetch(job_id)
        return result


def unsafe_client(tmp_path: Path) -> SandboxClient:
    cfg = WorkerConfig(root=tmp_path / "sb", backend="none", allow_unsafe=True)
    return SandboxClient(InlineWorkerTransport(tmp_path / "sb", cfg), poll_s=0.01)


NB = notebook_json([
    "import json\ninputs = json.load(open('inputs.json'))",
    "print('working')\nprint(json.dumps({'double': inputs['x'] * 2}))",
])


async def test_notebook_job_roundtrip_with_two_input_sets(tmp_path):
    res = await unsafe_client(tmp_path).run(JobSpec(
        kind="notebook", entry="m.ipynb", files={"m.ipynb": NB},
        runs=[NotebookRun(inputs={"x": 2.0}), NotebookRun(inputs={"x": 3.0})], timeout_s=30,
    ))
    assert res.ok, res
    assert [json.loads(r.stdout.strip().splitlines()[-1])["double"] for r in res.runs] == [4.0, 6.0]
    assert not (tmp_path / "sb" / "inbox").exists() or not any((tmp_path / "sb" / "inbox").iterdir())


async def test_child_environment_is_empty_of_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-leak")
    nb = notebook_json(["import os, json\nprint(json.dumps({'n': float(len([k for k in os.environ if 'KEY' in k]))}))"])
    res = await unsafe_client(tmp_path).run(JobSpec(kind="notebook", entry="m.ipynb", files={"m.ipynb": nb},
                                                    runs=[NotebookRun(inputs={})], timeout_s=30))
    assert json.loads(res.runs[0].stdout.strip())["n"] == 0.0


async def test_timeout_kills_the_job(tmp_path):
    nb = notebook_json(["import time\ntime.sleep(30)"])
    res = await unsafe_client(tmp_path).run(JobSpec(kind="notebook", entry="m.ipynb", files={"m.ipynb": nb},
                                                    runs=[NotebookRun(inputs={})], timeout_s=1))
    assert not res.ok and res.runs[0].timed_out


async def test_unsafe_backend_refused_without_flag(tmp_path):
    cfg = WorkerConfig(root=tmp_path / "sb", backend="none")
    transport = InlineWorkerTransport(tmp_path / "sb", cfg)
    res = await SandboxClient(transport, poll_s=0.01).run(
        JobSpec(kind="notebook", entry="m.ipynb", files={"m.ipynb": NB}, runs=[NotebookRun(inputs={"x": 1})]))
    assert not res.ok and "refused" in res.error


def test_job_files_cannot_escape(tmp_path):
    with pytest.raises(SandboxError):
        write_job_dir(tmp_path, JobSpec(kind="lean", entry="a.lean", files={"../evil": "x"}))


def test_bwrap_argv_isolates(tmp_path):
    cfg = WorkerConfig(root=tmp_path, backend="bwrap", lean_project=tmp_path)
    argv = bwrap_argv(cfg, tmp_path / "w", ["python", "/work/notebook.py"])
    for flag in ("--unshare-all", "--clearenv", "--die-with-parent", "--new-session"):
        assert flag in argv
    assert argv[argv.index("--bind") + 2] == "/work"
    assert ["--ro-bind", str(tmp_path), "/lean"] == argv[argv.index("/lean") - 2: argv.index("/lean") + 1]
    assert "--share-net" not in argv
    assert argv[-3:] == ["--", "python", "/work/notebook.py"]


def test_jail_binds_every_hop_of_a_uv_venv_interpreter(tmp_path):
    real = tmp_path / "uv" / "cpython-3.12.16" / "bin"
    real.mkdir(parents=True)
    (real / "python3.12").write_text("")
    (tmp_path / "uv" / "cpython-3.12").symlink_to(tmp_path / "uv" / "cpython-3.12.16")
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(tmp_path / "uv" / "cpython-3.12" / "bin" / "python3.12")
    paths = WorkerConfig(root=tmp_path, backend="bwrap", python=str(venv / "python")).ro_paths()
    assert tmp_path / "uv" / "cpython-3.12" in paths
    assert (tmp_path / "uv" / "cpython-3.12.16").resolve() in paths
    assert tmp_path / "venv" in paths


def test_sbpl_profile_denies_network_and_home(tmp_path):
    profile = sbpl_profile(WorkerConfig(root=tmp_path, backend="sandbox-exec"), tmp_path / "w")
    assert "(deny default)" in profile and "(deny network*)" in profile
    assert str(Path.home()) + '"' not in profile


def test_notebook_code_flattens_cells():
    assert notebook_code(notebook_json(["a = 1", "print(a)"])) == "a = 1\n\nprint(a)"


@pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS only")
async def test_macos_sandbox_exec_blocks_network_home_and_outside_writes(tmp_path):
    probe = notebook_json([
        "import json, os, socket, pathlib\nres = {}\n"
        "try:\n    socket.socket().bind(('127.0.0.1', 0)); res['net'] = 1.0\n"
        "except OSError:\n    res['net'] = 0.0\n"
        "try:\n    os.listdir(os.path.expanduser('~/.ssh')); res['home'] = 1.0\n"
        "except OSError:\n    res['home'] = 0.0\n"
        f"try:\n    pathlib.Path('{tmp_path}/outside.txt').write_text('x'); res['write'] = 1.0\n"
        "except OSError:\n    res['write'] = 0.0\n"
        "pathlib.Path('inside.txt').write_text('ok')\nprint(json.dumps(res))",
    ])
    cfg = WorkerConfig(root=tmp_path / "sb", backend="sandbox-exec")
    real_home_ssh = Path.home() / ".ssh"
    cfg_client = SandboxClient(InlineWorkerTransport(tmp_path / "sb", cfg), poll_s=0.01)
    res = await cfg_client.run(JobSpec(kind="notebook", entry="m.ipynb", files={"m.ipynb": probe},
                                       runs=[NotebookRun(inputs={})], timeout_s=30))
    assert res.ok, res.runs[0].stderr if res.runs else res.error
    out = json.loads(res.runs[0].stdout.strip().splitlines()[-1])
    assert out["net"] == 0.0
    assert out["write"] == 0.0
    if real_home_ssh.exists():
        assert out["home"] == 0.0
