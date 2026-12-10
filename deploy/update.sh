#!/usr/bin/env bash
# Auto-update from GitHub: fast-forward to origin/main, sync deps, run the offline tests, restart.
# If the tests fail on the new commit, the checkout goes back to the previous commit and nothing restarts.
# Used by the home machine (launchd, every 5 minutes) and the droplets (systemd timer).
#   deploy/update.sh [--force-restart]
set -euo pipefail

APP_DIR="${RESEARCH_APP_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
BRANCH="${RESEARCH_DEPLOY_BRANCH:-main}"
LOG_DIR="${RESEARCH_LOG_DIR:-$APP_DIR/state/logs}"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
mkdir -p "$LOG_DIR"
exec >>"$LOG_DIR/update.log" 2>&1

log() { echo "$(date -u +%FT%TZ) $*"; }
cd "$APP_DIR"

lock="$APP_DIR/state/update.lock"
mkdir -p "$APP_DIR/state"
if ! mkdir "$lock" 2>/dev/null; then
  log "another update is running"; exit 0
fi
trap 'rmdir "$lock"' EXIT

# The bulk worker holds a crawl window in flight; restarting it drops that window, so it only restarts when a
# file it imports (or its dependencies, ingest config or run wrapper) changed.
bulk_affected() {
  local changed modules
  changed=$(git diff --name-only "$1" "$2")
  echo "$changed" | grep -qE '^(uv\.lock|pyproject\.toml|config/ingest\.toml|deploy/run-with-env\.sh)$' && return 0
  modules=$("$UV" run --quiet python -c '
import pathlib, sys
import research.bulk.cli
root = pathlib.Path.cwd()
for m in list(sys.modules.values()):
    f = getattr(m, "__file__", None)
    if f and m.__name__.startswith("research"):
        print(pathlib.Path(f).resolve().relative_to(root))
') || return 0
  grep -qxF -f <(echo "$modules") <<<"$changed"
}

# Unit files change with the code (an Environment= line, a new unit). The root-owned helper installs the
# committed ones that changed and reloads systemd; it prints their names. Hosts without it (the home
# machine) skip this.
INSTALL_UNITS=/usr/local/sbin/research-install-units
install_units() {
  [ "$(uname -s)" = Linux ] && [ -x "$INSTALL_UNITS" ] || return 0
  sudo -n "$INSTALL_UNITS" || log "unit install failed; services keep their old unit files"
}

# A restart kills the epoch the API is running (20261210T194201Z-a60eaa was cancelled by a deploy). Before
# restarting, pause new epochs and wait for the running one, up to DRAIN_MAX_S; the restart clears the pause.
DRAIN_MAX_S="${RESEARCH_DRAIN_MAX_S:-10800}"
API="${RESEARCH_SERVICE_URL:-http://127.0.0.1:8710}"
api_token() {
  sed -n 's/^RESEARCH_API_TOKEN=//p' "${CREDENTIALS_DIRECTORY:-/nonexistent}/scheduler.env" 2>/dev/null | head -1
}
running_epoch() {
  curl -sf -m 10 -H "Authorization: Bearer $1" "$API/status" 2>/dev/null |
    "$UV" run --quiet python -c 'import json, sys; print(json.load(sys.stdin)["queue"].get("running") or "")' 2>/dev/null
}
drain_queue() {
  local token running waited=0
  token=$(api_token)
  [ -n "$token" ] || return 0
  running=$(running_epoch "$token")
  [ -n "$running" ] || return 0
  curl -sf -m 10 -X POST -H "Authorization: Bearer $token" "$API/queue/pause" >/dev/null 2>&1 || true
  log "draining: epoch $running is running; new epochs paused until the restart"
  while [ -n "$running" ] && [ "$waited" -lt "$DRAIN_MAX_S" ]; do
    sleep 30; waited=$((waited + 30))
    running=$(running_epoch "$token")
  done
  [ -n "$running" ] && log "drain timed out after ${waited}s; restarting with $running still running" || \
    log "drained after ${waited}s"
}

restart_services() {
  local bulk="${1:-1}"
  case "$(uname -s)" in
    Darwin)
      for svc in api sandbox reviewer scheduler bulk worker; do
        [ "$svc" = bulk ] && [ "$bulk" = 0 ] && continue
        launchctl kickstart -k "gui/$(id -u)/com.alphainertia.research.$svc" 2>/dev/null || true
      done ;;
    Linux)
      drain_queue
      for svc in research-api research-reviewer research-scheduler research-bulk; do
        [ "$svc" = research-bulk ] && [ "$bulk" = 0 ] && continue
        sudo -n systemctl restart "$svc" 2>/dev/null || systemctl --user restart "$svc" 2>/dev/null || true
      done ;;
  esac
  [ "$bulk" = 0 ] && log "services restarted (bulk worker unaffected, left running)" || log "services restarted"
}

if ! git fetch --quiet origin "$BRANCH"; then
  log "fetch failed; will retry next run"; exit 0
fi
current=$(git rev-parse HEAD)
target=$(git rev-parse "origin/$BRANCH")

if [ "$current" = "$target" ]; then
  [ "${1:-}" = "--force-restart" ] && restart_services
  exit 0
fi

if ! git merge-base --is-ancestor "$current" "$target"; then
  log "origin/$BRANCH is not a fast-forward of $current; refusing to update"; exit 1
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  log "local changes in tracked files; refusing to update"; exit 1
fi

log "updating $current -> $target"
git merge --ff-only --quiet "$target"
if "$UV" sync --locked --quiet && "$UV" run --quiet pytest -q -x >"$LOG_DIR/update-tests.log" 2>&1; then
  units=$(install_units)
  [ -n "$units" ] && log "installed units: $(echo $units)"
  if bulk_affected "$current" "$target" || grep -qx research-bulk.service <<<"$units"; then
    restart_services 1
  else
    restart_services 0
  fi
  log "now at $target"
else
  log "tests failed on $target; rolling back to $current (see update-tests.log)"
  git reset --hard --quiet "$current"
  "$UV" sync --locked --quiet || true
  exit 1
fi
