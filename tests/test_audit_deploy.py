"""Audit deployment: units, the root installer, Slack setup, and the archive pull."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "deploy" / "audit"
UNITS = AUDIT / "systemd"


@pytest.mark.parametrize("script", sorted(p.name for p in AUDIT.glob("*.sh")))
def test_audit_scripts_parse(script):
    subprocess.run(["bash", "-n", str(AUDIT / script)], check=True)


def test_writer_runs_as_the_audit_user_from_root_owned_code_without_network():
    unit = (UNITS / "research-audit.service").read_text()
    assert "User=research-audit" in unit and "PrivateNetwork=yes" in unit and "RestrictAddressFamilies=AF_UNIX" in unit
    assert "/opt/research-audit/current/" in unit and "/srv/research" not in unit
    assert "ReadWritePaths=/var/lib/research-audit\n" in unit and "LoadCredential" not in unit


def test_socket_lets_the_research_group_connect_but_the_audit_user_own_it():
    sock = (UNITS / "research-audit.socket").read_text()
    assert "SocketUser=research-audit" in sock and "SocketGroup=research" in sock and "SocketMode=0660" in sock
    api = (ROOT / "deploy" / "digitalocean" / "systemd" / "research-api.service").read_text()
    assert "Environment=AUDIT_SOCKET=/run/research-audit.sock" in api


@pytest.mark.parametrize("name", sorted(p.name for p in UNITS.glob("*.service")))
def test_audit_units_never_use_the_research_checkout_or_service_env(name):
    unit = (UNITS / name).read_text()
    assert "/srv/research" not in unit and "service.env" not in unit
    if name != "research-audit-update.service":
        assert "User=research-audit" in unit and "NoNewPrivileges=yes" in unit


def test_tokens_live_only_in_a_root_mode_600_credential():
    mirror = (UNITS / "research-audit-mirror.service").read_text()
    assert "LoadCredential=slack.env:/etc/research-audit/slack.env" in mirror
    setup = (AUDIT / "slack-setup.sh").read_text()
    assert "read -rsp" in setup and "chmod 600" in setup and 'printf \'%s\' "$bot" | check' in setup
    assert "echo \"$bot\"" not in setup and "curl" not in setup  # never on argv, never echoed
    installer = (AUDIT / "install-audit.sh").read_text()
    assert 'install -m 600 -o root -g root /dev/null "$ETC/slack.env"' in installer


def test_installer_fetches_github_main_and_pins_hashes():
    installer = (AUDIT / "install-audit.sh").read_text()
    assert "https://github.com/illyanyc/alpha-intertia-tech-research.git" in installer
    assert "--require-hashes" in installer and "chattr +a" in installer
    assert "/srv/research" not in installer
    reqs = (AUDIT / "requirements.txt").read_text()
    for name in ("cryptography", "httpx", "websockets", "boto3"):
        assert re.search(rf"^{name}==", reqs, re.M)
    assert all("--hash=sha256:" in block for block in reqs.split("==")[1:])


def test_slack_manifest_is_socket_mode_with_private_channel_scopes_only():
    manifest = json.loads((AUDIT / "slack-manifest.json").read_text())
    assert manifest["settings"]["socket_mode_enabled"] is True
    scopes = set(manifest["oauth_config"]["scopes"]["bot"])
    assert scopes == {"chat:write", "chat:write.customize", "groups:write", "groups:read", "commands"}
    assert "request_url" not in json.dumps(manifest)


def test_archive_account_is_read_only_rrsync():
    keys = (AUDIT / "archive_authorized_keys").read_text().strip().splitlines()
    assert keys and all(k.startswith('restrict,command="/usr/bin/rrsync -ro /var/lib/research-audit-exports/"')
                        for k in keys)
    pull = (AUDIT / "archive-pull.sh").read_text()
    assert "--ignore-existing" in pull and "--delete" not in pull
