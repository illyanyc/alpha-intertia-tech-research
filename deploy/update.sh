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

restart_services() {
  case "$(uname -s)" in
    Darwin)
      for svc in api sandbox reviewer scheduler bulk worker; do
        launchctl kickstart -k "gui/$(id -u)/com.alphainertia.research.$svc" 2>/dev/null || true
      done ;;
    Linux)
      for svc in research-api research-reviewer research-scheduler research-bulk; do
        sudo -n systemctl restart "$svc" 2>/dev/null || systemctl --user restart "$svc" 2>/dev/null || true
      done ;;
  esac
  log "services restarted"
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
  restart_services
  log "now at $target"
else
  log "tests failed on $target; rolling back to $current (see update-tests.log)"
  git reset --hard --quiet "$current"
  "$UV" sync --locked --quiet || true
  exit 1
fi
