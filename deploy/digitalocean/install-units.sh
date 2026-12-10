#!/usr/bin/env bash
# Install the agent droplet's systemd units from the checkout's committed tree. Runs as root, installed
# at /usr/local/sbin/research-install-units (root-owned; this repo copy is the source, installed by
# cloud-init and re-installed by hand when it changes). deploy/update.sh calls it through sudo, no args.
#
# The research user owns the checkout, so this refuses anything that would let it become root: only
# committed content (git HEAD, not the working tree), only research-*.service|timer|socket names, and
# no service that runs as root (no User=, User=root) or with privileged exec prefixes (+, !), and no service
# that runs as any user outside ALLOWED_USERS (the audit users' units come only from research-install-audit).
#
# Prints the names of the units it installed, one per line, after daemon-reload. Changed units outside
# the set update.sh restarts itself are restarted here when active.
set -euo pipefail

# Overridable for tests only: sudo resets the environment, so the research user cannot redirect these.
APP_DIR="${RESEARCH_UNITS_APP_DIR:-/srv/research/app}"
SRC=deploy/digitalocean/systemd
DEST="${RESEARCH_UNITS_DEST:-/etc/systemd/system}"
SYSTEMCTL="${RESEARCH_UNITS_SYSTEMCTL:-systemctl}"
# Runs on the sandbox droplet, not here.
SKIP=" research-sandbox-worker.service "
# Restarted by update.sh (the bulk worker only when its code changed); research-update.* runs update.sh.
ALLOWED_USERS=" research research-reviewer sandbox "
CORE=" research-api.service research-reviewer.service research-scheduler.service research-bulk.service research-update.service research-update.timer "

git_() { git -c safe.directory="$APP_DIR" -C "$APP_DIR" "$@"; }

check_unit() {  # name, content -> refuses a unit that would run privileged
  local name="$1" body="$2"
  [[ "$name" =~ ^research-[a-z0-9-]+@?\.(service|timer|socket)$ ]] || { echo "refused $name: name" >&2; return 1; }
  [[ "$name" == research-audit* ]] && { echo "refused $name: audit units come from research-install-audit" >&2; return 1; }
  if grep -qE '^(User|Group|SupplementaryGroups|SocketUser|SocketGroup)=.*research-(audit|archive)' <<<"$body"; then
    echo "refused $name: audit users" >&2; return 1
  fi
  if [[ "$name" == *.service ]]; then
    if ! grep -qE '^User=[a-z][a-z0-9-]*$' <<<"$body" && ! grep -qx 'DynamicUser=yes' <<<"$body"; then
      echo "refused $name: no User= (would run as root)" >&2; return 1
    fi
    local user
    user=$(grep -m1 -oE '^User=[a-z][a-z0-9-]*$' <<<"$body" | cut -d= -f2 || true)
    if [ -n "$user" ] && [[ "$ALLOWED_USERS" != *" $user "* ]]; then
      echo "refused $name: User=$user is not allowed" >&2; return 1
    fi
    if grep -qE '^User=root$|^Exec[A-Za-z]*=[-@:]*[+!]|^AmbientCapabilities=|^(Group|SupplementaryGroups)=.*\b(root|sudo|adm|disk)\b' \
        <<<"$body"; then
      echo "refused $name: runs privileged" >&2; return 1
    fi
  fi
}

changed=()
while IFS= read -r path; do
  name=$(basename "$path")
  [[ "$SKIP" == *" $name "* ]] && continue
  body=$(git_ show "HEAD:$path")
  check_unit "$name" "$body" || continue
  if [ -f "$DEST/$name" ] && [ "$(cat "$DEST/$name")" = "$body" ]; then
    continue
  fi
  printf '%s\n' "$body" > "$DEST/$name.new"
  chmod 644 "$DEST/$name.new"
  mv "$DEST/$name.new" "$DEST/$name"
  changed+=("$name")
done < <(git_ ls-tree --name-only "HEAD:$SRC" | sed "s|^|$SRC/|")

[ ${#changed[@]} -eq 0 ] && exit 0
"$SYSTEMCTL" daemon-reload
for name in "${changed[@]}"; do
  echo "$name"
  [[ "$CORE" == *" $name "* || "$name" == *@.service ]] && continue
  if "$SYSTEMCTL" is-active --quiet "$name"; then "$SYSTEMCTL" restart "$name"; fi
done
