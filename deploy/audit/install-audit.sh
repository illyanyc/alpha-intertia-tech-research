#!/usr/bin/env bash
# Install or update the audit services on the agent droplet. Runs as root, installed at
# /usr/local/sbin/research-install-audit and run by research-audit-update.timer every 10 minutes.
#
# Trust: the code comes from GitHub main through a root-owned clone (/opt/research-audit/repo), never
# from the research user's checkout, and runs from a root-owned release with its own venv built from
# deploy/audit/requirements.txt (hash-pinned) on the system Python. The research user has no sudo
# rule for this script, and install-units refuses units for the audit users, so no agent process can
# change the code the writer runs or become the research-audit user.
#
#   research-install-audit [--force]
set -euo pipefail

REPO_URL="${AUDIT_REPO_URL:-https://github.com/illyanyc/alpha-intertia-tech-research.git}"
BRANCH="${AUDIT_BRANCH:-main}"
BASE=/opt/research-audit
STATE=/var/lib/research-audit
EXPORTS=/var/lib/research-audit-exports
ETC=/etc/research-audit
UV=/usr/local/bin/uv
PY=/usr/bin/python3
export UV_CACHE_DIR=/var/cache/research-audit-uv UV_PYTHON_DOWNLOADS=never

log() { echo "$(date -u +%FT%TZ) research-install-audit: $*"; }

# Users, directories and config: idempotent.
id research-audit >/dev/null 2>&1 || useradd --system --user-group --home-dir "$STATE" --shell /usr/sbin/nologin research-audit
id research-archive >/dev/null 2>&1 || useradd --system --user-group --create-home --home-dir /var/lib/research-archive \
  --shell /bin/sh research-archive
install -d -m 700 -o research-audit -g research-audit "$STATE" "$STATE/keys"
install -d -m 2750 -o research-audit -g research-archive "$EXPORTS"
install -d -m 755 -o root -g root "$ETC" "$BASE"
[ -f "$ETC/slack.env" ] || install -m 600 -o root -g root /dev/null "$ETC/slack.env"
if [ ! -f "$ETC/audit.env" ]; then
  install -m 600 -o root -g root /dev/null "$ETC/audit.env"
  printf 'AUDIT_EXPORT_TARGETS=file://%s\n' "$EXPORTS" > "$ETC/audit.env"
fi
# The JSONL copy of the log is append-only at the filesystem level: only root can lift +a.
[ -f "$STATE/events.jsonl" ] || install -m 600 -o research-audit -g research-audit /dev/null "$STATE/events.jsonl"
lsattr "$STATE/events.jsonl" | cut -d' ' -f1 | grep -q a || chattr +a "$STATE/events.jsonl"

if [ ! -x "$UV" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin INSTALLER_NO_MODIFY_PATH=1 sh
fi

[ -d "$BASE/repo/.git" ] || git clone --quiet --no-checkout "$REPO_URL" "$BASE/repo"
git -C "$BASE/repo" fetch --quiet origin "$BRANCH"
rev=$(git -C "$BASE/repo" rev-parse FETCH_HEAD)
id=$(git -C "$BASE/repo" rev-parse "$rev:src/research/audit" "$rev:deploy/audit" | sha256sum | cut -c1-16)
if [ "$(cat "$BASE/installed" 2>/dev/null)" = "$id" ] && [ "${1:-}" != "--force" ]; then
  exit 0
fi

log "installing $id from $rev"
rel="$BASE/releases/$id"
rm -rf "$rel.tmp"
mkdir -p "$rel.tmp"
git -C "$BASE/repo" archive "$rev" src/research/__init__.py src/research/audit deploy/audit | tar -x -C "$rel.tmp"
"$UV" venv --quiet --python "$PY" "$rel.tmp/venv"
"$UV" pip install --quiet --python "$rel.tmp/venv/bin/python" --require-hashes -r "$rel.tmp/deploy/audit/requirements.txt"
PYTHONPATH="$rel.tmp/src" "$rel.tmp/venv/bin/python" -c "import research.audit.cli"
chmod -R go-w "$rel.tmp"
rm -rf "$rel"
mv "$rel.tmp" "$rel"
ln -sfn "$rel" "$BASE/current.new"
mv -T "$BASE/current.new" "$BASE/current"

for unit in "$rel"/deploy/audit/systemd/research-audit*; do
  install -m 644 -o root -g root "$unit" "/etc/systemd/system/$(basename "$unit")"
done
install -m 755 -o root -g root "$rel/deploy/audit/install-audit.sh" /usr/local/sbin/research-install-audit
install -m 755 -o root -g root "$rel/deploy/audit/slack-setup.sh" /usr/local/sbin/research-audit-slack-setup
install -d -m 755 -o root -g root /var/lib/research-archive/.ssh
install -m 644 -o root -g root "$rel/deploy/audit/archive_authorized_keys" /var/lib/research-archive/.ssh/authorized_keys

systemctl daemon-reload
systemctl enable --quiet --now research-audit.socket research-audit-export.timer research-audit-update.timer
systemctl enable --quiet research-audit.service research-audit-mirror.service
systemctl restart research-audit.service research-audit-mirror.service
echo "$id" > "$BASE/installed"
ls -1dt "$BASE"/releases/* | tail -n +4 | xargs -r rm -rf
log "installed $id"
