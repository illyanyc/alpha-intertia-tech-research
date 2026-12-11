"""Static checks on deployment files. Nothing here touches a network or a cloud account."""

import json
import os
import plistlib
import py_compile
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from research.evals import REPEATS
from research.graph.store import new_build_id
from research.models_client import Routing
from research.selfdev.scheduler import AutonomyConfig
from research.spend import Caps, PriceTable

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
SECRET_SHAPES = re.compile(r"(sk-ant-|sk-proj-|AIza[0-9A-Za-z]|tpuf_[A-Za-z0-9]{8}|dop_v1_|ghp_|github_pat_)")


@pytest.mark.parametrize("plist", sorted((DEPLOY / "home" / "launchd").glob("*.plist")), ids=lambda p: p.name)
def test_launchd_plists_parse_and_hold_no_secrets(plist):
    data = plistlib.loads(plist.read_bytes())
    assert data["Label"] == plist.stem
    env = data.get("EnvironmentVariables", {})
    assert not any("KEY" in k or "TOKEN" in k for k in env)
    if plist.stem.endswith(("api", "reviewer", "scheduler")):
        assert data["ProgramArguments"][1].endswith("run-with-env.sh")
    if plist.stem.endswith("reviewer"):
        assert data["ProgramArguments"][2].endswith("reviewer.env")
    if plist.stem.endswith("scheduler"):
        assert data["ProgramArguments"][2].endswith("scheduler.env")
        assert data["ProgramArguments"][4].endswith("research-scheduler")
    if plist.stem.endswith("sandbox"):
        args = data["ProgramArguments"]
        assert "sandbox-exec" in args and "run-with-env.sh" not in " ".join(args)


def test_reviewer_unit_is_locked_down():
    unit = (DEPLOY / "digitalocean" / "systemd" / "research-reviewer.service").read_text()
    assert "reviewer.env" in unit and "service.env:" not in unit
    assert "InaccessiblePaths=/srv/research/app/evals/heldout.json" in unit
    assert "IPAddressDeny=any" in unit and "NoNewPrivileges=yes" in unit
    assert "User=research-reviewer" in unit


def test_sandbox_worker_unit_has_no_network_and_no_credentials():
    unit = (DEPLOY / "digitalocean" / "systemd" / "research-sandbox-worker.service").read_text()
    assert "PrivateNetwork=yes" in unit and "--backend bwrap" in unit
    assert "LoadCredential" not in unit and "EnvironmentFile" not in unit


def test_sandbox_lean_data_limit_leaves_room_above_a_mathlib_import():
    """Re-cert 0a4aff: `import Mathlib` takes about 12 GB of VmData, and at a 16 GB RLIMIT_DATA a heavier proof
    could not allocate thread stacks ("failed to create thread"). RAM stays bounded by MemoryMax."""
    unit = (DEPLOY / "digitalocean" / "systemd" / "research-sandbox-worker.service").read_text()
    mem_mb = int(re.search(r"SANDBOX_MEM_MB=(\d+)", unit).group(1))
    assert mem_mb >= 32768 and "MemoryMax=7G" in unit


def test_api_unit_loads_keys_as_a_credential_not_environment():
    unit = (DEPLOY / "digitalocean" / "systemd" / "research-api.service").read_text()
    assert "LoadCredential=service.env:/etc/research/service.env" in unit
    assert "Environment=ANTHROPIC" not in unit and "ProtectSystem=strict" in unit


def test_update_script_only_fast_forwards_and_tests_before_restart():
    script = (DEPLOY / "update.sh").read_text()
    assert "merge --ff-only" in script and "--is-ancestor" in script
    tested = script.index('pytest -q -x >"$LOG_DIR/update-tests.log"')
    assert tested < script.index("units=$(install_units)") < script.index('    restart_services 1\n  else')
    assert "rolling back" in script


def test_update_script_restarts_bulk_only_when_its_imports_change(tmp_path):
    script = (DEPLOY / "update.sh").read_text()
    fn = script[script.index("bulk_affected() {"):script.index("\n}\n", script.index("bulk_affected() {")) + 3]
    repo = Path(__file__).resolve().parents[1]
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(f'#!/bin/sh\nshift 2\nshift\nexec {sys.executable} "$@"\n')  # drop "run --quiet python"
    fake_uv.chmod(0o755)
    probe = tmp_path / "probe.sh"
    probe.write_text(f'set -euo pipefail\nUV={fake_uv}\n{fn}\n'
                     'git() { printf "%s\\n" $CHANGED; }\n'
                     'if bulk_affected a b; then echo yes; else echo no; fi\n')

    def affected(*changed: str) -> str:
        env = {**os.environ, "CHANGED": " ".join(changed)}
        return subprocess.run(["bash", str(probe)], cwd=repo, env=env, capture_output=True, text=True,
                              check=True).stdout.strip()

    assert affected("src/research/bulk/pipeline.py") == "yes"
    assert affected("config/ingest.toml") == "yes"
    assert affected("dashboard/README.md", "tests/test_deploy.py") == "no"


def test_scheduler_is_restarted_by_the_updater_and_never_reads_service_env():
    script = (DEPLOY / "update.sh").read_text()
    assert "api sandbox reviewer scheduler" in script and "research-scheduler" in script
    unit = (DEPLOY / "digitalocean" / "systemd" / "research-scheduler.service").read_text()
    assert "LoadCredential=scheduler.env:/etc/research/scheduler.env" in unit
    assert "InaccessiblePaths=/etc/research/service.env" in unit


def test_selfdev_gate_runs_trusted_code_and_frozen_evals():
    wf = (ROOT / ".github" / "workflows" / "selfdev-gate.yml").read_text()
    assert "\n  pull_request:\n" in wf and "persist-credentials: false" in wf and "labeled]" in wf
    guard_job = wf.split("\n  evals:\n")[0]
    assert "github.event.pull_request.head.sha" not in guard_job  # the guard reads the PR only as data
    assert "python -m research.selfdev.guard" in guard_job
    evals_job = wf.split("\n  evals:\n")[1]
    assert "needs.guard.outputs.eligible == 'true'" in evals_job and "revert != 'true'" in evals_job
    assert "github.event.label.name == 'run-evals'" in evals_job  # only the scheduler's label spends
    assert 'cp -R "base/$p" "head/$p"' in evals_job and "--caps config/eval-caps.toml" in evals_job
    assert evals_job.count("python -m research.evals") == 1  # one full run per PR
    assert "LABELER: ${{ github.event.sender.login }}" in evals_job
    assert "--gate" in evals_job and "environment: selfdev-evals" in evals_job


def test_autonomy_config_defaults_are_safe():
    cfg = AutonomyConfig.load(ROOT / "config" / "autonomy.toml")
    assert cfg.automerge is False and cfg.max_consecutive_rollbacks == 3 and cfg.dev_cycle_after_epoch
    assert cfg.nightly_eval_cmd == ["/bin/bash", "deploy/run-evals.sh", "{out}"]
    runner = (DEPLOY / "run-evals.sh").read_text()
    unit = (DEPLOY / "digitalocean" / "systemd" / "research-eval@.service").read_text()
    for text in (runner, unit):  # both paths: eval caps, their own state dir, the held-out set
        assert "--caps config/eval-caps.toml" in text and "RESEARCH_STATE_DIR=state/eval-nightly" in text
        assert "--heldout evals/heldout.json" in text
    eval_caps = Caps.load(ROOT / "config" / "eval-caps.toml")
    assert eval_caps.confirmed
    assert eval_caps.epochs_per_day * eval_caps.epoch_usd <= eval_caps.day_usd  # one full run fits a day
    cases = json.loads((ROOT / "evals" / "cases.json").read_text())
    epoch_cases = [c for c in (cases if isinstance(cases, list) else cases["cases"]) if c["kind"] != "retrieval"]
    assert eval_caps.epochs_per_day >= len(epoch_cases) * REPEATS  # every epoch of a full run can start
    assert eval_caps.epochs_per_day * eval_caps.epoch_usd <= eval_caps.month_usd  # a full run fits the month
    assert cfg.nightly_eval_min_days == 7
    main_caps = Caps.load(ROOT / "config" / "caps.toml")
    # Illya's approved ceiling (2026-12-10): $3,000 a month for research epochs plus the $50 eval cap.
    assert main_caps.month_usd + eval_caps.month_usd <= 3050
    assert eval_caps.month_usd <= main_caps.month_usd
    routing = Routing.load(ROOT / "config" / "models.toml")
    holds = routing.lab.pi_decision_hold_usd + routing.lab.faculty_hold_usd
    assert eval_caps.epoch_usd >= holds + 1.50, "a live eval epoch must fit its lab holds and still do the work"
    route = routing.agents["developer"]
    assert route.model in PriceTable.load(ROOT / "config" / "prices.toml").models
    assert "epochs_per_day" not in tomllib.loads((ROOT / "config" / "caps.toml").read_text())  # continuous research
    assert cfg.continuous


def test_provision_is_dry_run_by_default():
    script = (DEPLOY / "digitalocean" / "provision.sh").read_text()
    assert 'YES=0' in script and 'if [ "$YES" = 1 ]; then "$@"; fi' in script
    assert "tag:research-agent" in script


@pytest.mark.parametrize("script", ["deploy/run-with-env.sh", "deploy/update.sh", "deploy/home/install.sh",
                                    "deploy/digitalocean/provision.sh"])
def test_shell_scripts_parse(script):
    subprocess.run(["bash", "-n", str(ROOT / script)], check=True)


def test_run_with_env_refuses_loose_permissions(tmp_path):
    env = tmp_path / "x.env"
    env.write_text("FOO=bar\n")
    env.chmod(0o644)
    bad = subprocess.run(["bash", str(DEPLOY / "run-with-env.sh"), str(env), "--", "true"], capture_output=True)
    assert bad.returncode == 78
    env.chmod(0o600)
    out = subprocess.run(["bash", str(DEPLOY / "run-with-env.sh"), str(env), "--", "bash", "-c", "echo $FOO"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "bar"


def test_run_with_env_accepts_systemd_credentials_only_in_their_directory(tmp_path):
    creds = tmp_path / "credentials"
    creds.mkdir()
    env = creds / "service.env"
    env.write_text("FOO=bar\n")
    env.chmod(0o440)
    cmd = ["bash", str(DEPLOY / "run-with-env.sh"), str(env), "--", "bash", "-c", "echo $FOO"]
    assert subprocess.run(cmd, capture_output=True).returncode == 78
    out = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "CREDENTIALS_DIRECTORY": str(creds)})
    assert out.returncode == 0 and out.stdout.strip() == "bar"


def test_modal_app_compiles_without_importing_modal(tmp_path):
    py_compile.compile(str(DEPLOY / "modal" / "modal_app.py"), cfile=str(tmp_path / "m.pyc"), doraise=True)
    source = (DEPLOY / "modal" / "modal_app.py").read_text()
    assert "block_network=True" in source and "secrets=[]" in source


def test_no_secret_shapes_in_deploy_or_docs():
    for path in [*DEPLOY.rglob("*"), *(ROOT / "docs").rglob("*.md"), ROOT / ".env.example"]:
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            assert not SECRET_SHAPES.search(path.read_text()), path


def test_env_example_has_names_only():
    for line in (ROOT / ".env.example").read_text().splitlines():
        if line and not line.startswith("#"):
            name, _, value = line.partition("=")
            assert value == "", f"{name} must be empty in .env.example"


def test_env_example_lists_anthropic_and_optional_modal_only():
    names = {ln.split("=")[0] for ln in (ROOT / ".env.example").read_text().splitlines() if "=" in ln}
    assert {"ANTHROPIC_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"} <= names
    assert not {"OPENAI_API_KEY", "GEMINI_API_KEY"} & names


def test_modal_embedder_app_contract(tmp_path):
    path = DEPLOY / "modal" / "embedder_app.py"
    py_compile.compile(str(path), cfile=str(tmp_path / "e.pyc"), doraise=True)
    src = path.read_text()
    assert "from __future__ import annotations" not in src  # FastAPI must resolve the local request model
    assert src.count("min_containers=0") == 2  # both endpoints scale to zero
    cpu_cls = src[src.index("class Embedder(_EmbedderBase)") - 300: src.index("class Embedder(_EmbedderBase)")]
    assert "gpu=" not in cpu_cls and 'gpu="L4"' in src
    assert 'Secret.from_name("research-embedder")' in src and "compare_digest" in src
    assert '"search_query: "' in src and '"search_document: "' in src
    assert "nomic-embed-text-v1.5" in src and "nomic-embed-vision-v1.5" in src


def _units_repo(tmp_path):
    repo = tmp_path / "app"
    shutil.copytree(DEPLOY / "digitalocean" / "systemd", repo / "deploy" / "digitalocean" / "systemd")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "units"], check=True)
    dest = tmp_path / "systemd"
    dest.mkdir()
    calls = tmp_path / "systemctl.log"
    fake = tmp_path / "systemctl"
    fake.write_text(f"#!/bin/sh\necho \"$@\" >> {calls}\n[ \"$1\" = is-active ] && exit 0\nexit 0\n")
    fake.chmod(0o755)
    env = {**os.environ, "RESEARCH_UNITS_APP_DIR": str(repo), "RESEARCH_UNITS_DEST": str(dest),
           "RESEARCH_UNITS_SYSTEMCTL": str(fake)}

    def run():
        out = subprocess.run(["bash", str(DEPLOY / "digitalocean" / "install-units.sh")], env=env,
                             capture_output=True, text=True, check=True)
        return out.stdout.split(), out.stderr

    return repo, dest, calls, git, run


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_unit_installer_installs_committed_changes_only(tmp_path):
    repo, dest, calls, git, run = _units_repo(tmp_path)
    first, _ = run()
    assert "research-scheduler.service" in first and "research-eval@.service" in first
    assert "research-graph@.service" in first
    assert "research-sandbox-worker.service" not in first  # the sandbox droplet's unit
    assert "RESEARCH_GRAPH_SCHEDULE=1" in (dest / "research-scheduler.service").read_text()
    assert run()[0] == []  # nothing changed, nothing installed
    unit = repo / "deploy/digitalocean/systemd/research-scheduler.service"
    unit.write_text(unit.read_text() + "# edited, not committed\n")
    assert run()[0] == []  # the working tree is not installed, only HEAD
    subprocess.run([*git, "commit", "-qam", "edit"], check=True)
    assert run()[0] == ["research-scheduler.service"]
    log = calls.read_text()
    assert "daemon-reload" in log and "restart research-scheduler.service" not in log  # update.sh restarts core
    assert "restart research-tailnet.service" in log  # a changed active non-core unit is restarted here


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("body", [
    "[Service]\nExecStart=/bin/true\n",                       # no User=: would run as root
    "[Service]\nUser=root\nExecStart=/bin/true\n",
    "[Service]\nUser=research\nExecStart=+/bin/true\n",       # privileged exec prefix
    "[Service]\nUser=research\nAmbientCapabilities=CAP_SYS_ADMIN\nExecStart=/bin/true\n",
    "[Service]\nUser=research\nSupplementaryGroups=sudo\nExecStart=/bin/true\n",
    "[Service]\nUser=research-audit\nExecStart=/bin/true\n",     # would become the audit log's owner
    "[Service]\nUser=nobody\nExecStart=/bin/true\n",             # any user outside the allowlist
    "[Service]\nUser=research\nGroup=research-audit\nExecStart=/bin/true\n",
])
def test_unit_installer_refuses_units_that_would_run_privileged(tmp_path, body):
    repo, dest, _, git, run = _units_repo(tmp_path)
    (repo / "deploy/digitalocean/systemd/research-evil.service").write_text(body)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "evil"], check=True)
    installed, err = run()
    assert "research-evil.service" not in installed and not (dest / "research-evil.service").exists()
    assert "refused research-evil.service" in err


def test_graph_jobs_run_as_dated_units_the_research_user_may_only_start():
    unit = (DEPLOY / "digitalocean" / "systemd" / "research-graph@.service").read_text()
    assert "User=research" in unit and "LoadCredential=service.env:/etc/research/service.env" in unit
    assert "research-graph unit-job %i" in unit and "Type=oneshot" in unit
    rule = (DEPLOY / "digitalocean" / "50-research-graph.rules").read_text()
    pattern = re.search(r"/(\^research-graph@.*\$)/", rule).group(1).replace("\\.", ".")
    assert re.fullmatch(pattern, f"research-graph@{new_build_id()}.service")
    assert not re.fullmatch(pattern, "research-graph@x.service") and '"start"' in rule
    assert 'subject.user === "research"' in rule
    cloud = (DEPLOY / "digitalocean" / "cloud-init-agent.yaml").read_text()
    assert "50-research-graph.rules /etc/polkit-1/rules.d/" in cloud


def test_update_installs_changed_units_and_restarts_bulk_when_its_unit_changed():
    script = (DEPLOY / "update.sh").read_text()
    assert "/usr/local/sbin/research-install-units" in script and 'sudo -n "$INSTALL_UNITS"' in script
    assert "grep -qx research-bulk.service" in script
    cloud = (DEPLOY / "digitalocean" / "cloud-init-agent.yaml").read_text()
    assert 'NOPASSWD: /usr/local/sbin/research-install-units ""' in cloud  # no arguments allowed
    assert "50-research-eval.rules" in cloud
    rule = (DEPLOY / "digitalocean" / "50-research-eval.rules").read_text()
    assert 'subject.user === "research"' in rule and '"start"' in rule and "research-eval@[0-9]{4}" in rule


def test_a_deploy_drains_the_running_epoch_before_restarting():
    """A restart killed epoch 20261210T194201Z-a60eaa; with continuous research every deploy would."""
    script = (DEPLOY / "update.sh").read_text()
    linux = script[script.index("    Linux)"):]
    assert linux.index("drain_queue") < linux.index("systemctl restart")
    assert '"$API/queue/pause"' in script and "DRAIN_MAX_S" in script
    unit = (DEPLOY / "digitalocean" / "systemd" / "research-update.service").read_text()
    assert "LoadCredential=scheduler.env:/etc/research/scheduler.env" in unit and "TimeoutStartSec=" in unit
    assert "service.env" not in unit.replace("scheduler.env", "")  # never the provider keys


def test_drain_waits_for_the_running_epoch(tmp_path):
    """Run drain_queue against a fake API that reports one running epoch, then none."""
    creds = tmp_path / "creds"
    creds.mkdir()
    (creds / "scheduler.env").write_text("RESEARCH_API_TOKEN=tok\n")
    calls = tmp_path / "calls"
    curl = tmp_path / "curl"
    curl.write_text(f"""#!/bin/sh
echo "$*" >> {calls}
case "$*" in *queue/pause*) exit 0 ;; esac
n=$(grep -c status {calls})
if [ "$n" -le 2 ]; then echo '{{"queue": {{"running": "e1"}}}}'; else echo '{{"queue": {{"running": null}}}}'; fi
""")
    curl.chmod(0o755)
    py = tmp_path / "uvpy"
    py.write_text('#!/bin/sh\nshift 3\nexec python3 "$@"\n')  # "$UV" run --quiet python -c ... -> python3 -c ...
    py.chmod(0o755)
    script = (DEPLOY / "update.sh").read_text()
    funcs = script[script.index("DRAIN_MAX_S="):script.index("restart_services() {")]
    harness = f'set -u\nlog() {{ echo "$*"; }}\nUV={py}\nsleep() {{ :; }}\n{funcs}\ndrain_queue\n'
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "CREDENTIALS_DIRECTORY": str(creds)}
    out = subprocess.run(["bash", "-c", harness], env=env, capture_output=True, text=True, check=True)
    assert "draining: epoch e1 is running" in out.stdout and "drained after" in out.stdout
    assert "queue/pause" in calls.read_text()
