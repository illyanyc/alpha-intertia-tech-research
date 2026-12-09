"""Static checks on deployment files. Nothing here touches a network or a cloud account."""

import plistlib
import py_compile
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
SECRET_SHAPES = re.compile(r"(sk-ant-|sk-proj-|AIza[0-9A-Za-z]|tpuf_[A-Za-z0-9]{8}|dop_v1_|ghp_|github_pat_)")


@pytest.mark.parametrize("plist", sorted((DEPLOY / "home" / "launchd").glob("*.plist")), ids=lambda p: p.name)
def test_launchd_plists_parse_and_hold_no_secrets(plist):
    data = plistlib.loads(plist.read_bytes())
    assert data["Label"] == plist.stem
    env = data.get("EnvironmentVariables", {})
    assert not any("KEY" in k or "TOKEN" in k for k in env)
    if plist.stem.endswith(("api", "reviewer")):
        assert data["ProgramArguments"][1].endswith("run-with-env.sh")
    if plist.stem.endswith("reviewer"):
        assert data["ProgramArguments"][2].endswith("reviewer.env")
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


def test_api_unit_loads_keys_as_a_credential_not_environment():
    unit = (DEPLOY / "digitalocean" / "systemd" / "research-api.service").read_text()
    assert "LoadCredential=service.env:/etc/research/service.env" in unit
    assert "Environment=ANTHROPIC" not in unit and "ProtectSystem=strict" in unit


def test_update_script_only_fast_forwards_and_tests_before_restart():
    script = (DEPLOY / "update.sh").read_text()
    assert "merge --ff-only" in script and "--is-ancestor" in script
    assert script.index("pytest") < script.index("restart_services\n  log \"now at")
    assert "rolling back" in script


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
    assert "min_containers=0" in src and "gpu=" not in src
    assert 'Secret.from_name("research-embedder")' in src and "compare_digest" in src
    assert '"search_query: "' in src and '"search_document: "' in src
    assert "nomic-embed-text-v1.5" in src and "nomic-embed-vision-v1.5" in src
