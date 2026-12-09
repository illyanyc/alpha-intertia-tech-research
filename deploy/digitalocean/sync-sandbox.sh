#!/usr/bin/env bash
# Push the agent droplet's checkout to the sandbox droplet, which has no egress and cannot fetch.
# Run from a machine that can SSH as root to the agent (over Tailscale) and through it to the sandbox:
#   deploy/digitalocean/sync-sandbox.sh [agent-host] [sandbox-private-ip]
# Copies the worker code and sandbox/lean/checks, reinstalls the worker venv offline (no dependency
# changes: those need a rebuild with egress), installs the worker unit, and restarts the worker.
set -euo pipefail

AGENT="${1:-research-agent}"
SANDBOX="${2:-10.100.0.5}"
JUMP=(-J "root@$AGENT")

rev=$(ssh "root@$AGENT" 'sudo -u research git -C /srv/research/app rev-parse HEAD')
echo "syncing $rev to $SANDBOX"
ssh "root@$AGENT" "sudo -u research git -C /srv/research/app archive --format=tar $rev" |
  ssh "${JUMP[@]}" "root@$SANDBOX" "set -e
    rm -rf /srv/sandbox/src.new && mkdir /srv/sandbox/src.new && tar -x -C /srv/sandbox/src.new
    rm -rf /srv/sandbox/src && mv /srv/sandbox/src.new /srv/sandbox/src && echo $rev > /srv/sandbox/src/REVISION
    install -d /srv/sandbox/lean/checks && cp -r /srv/sandbox/src/sandbox/lean/checks/. /srv/sandbox/lean/checks/
    chown -R sandbox:sandbox /srv/sandbox/src /srv/sandbox/lean/checks
    sudo -u sandbox -H bash -lc '~/.local/bin/uv pip install -q --offline --no-deps --reinstall -p /srv/sandbox/worker-venv/bin/python /srv/sandbox/src'
    cp /srv/sandbox/src/deploy/digitalocean/systemd/research-sandbox-worker.service /etc/systemd/system/
    systemctl daemon-reload && systemctl restart research-sandbox-worker && systemctl is-active research-sandbox-worker"
