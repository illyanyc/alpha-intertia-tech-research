#!/usr/bin/env bash
# Set up this Mac as an execution worker for the research control plane (docs/mac-worker.md).
# Run from a clone of the repo. Idempotent: run it again to repair or update; nothing is redone
# that is already in place, and a working registration is kept.
#
#   scripts/setup-mac-worker.sh [--name NAME] [--url URL] [--with-lean] [--skip-sandbox-libs]
#                               [--reregister] [--code-stdin] [--no-start] [--uninstall]
#
#   1. Homebrew, uv, Python 3.14 (and 3.12 for the sandbox), Tailscale (asks you to `tailscale up`)
#   2. uv sync; the sandbox's Python 3.12 venv; optional Lean + Mathlib (--with-lean, several GB)
#   3. asks for the control-plane URL and a one-time registration code from the dashboard
#      (Execution -> Registration code), trades the code for a worker token, and stores the token in
#      the login keychain. The token never touches a file, a log, or a command line.
#   4. launchd agents: worker (polls the control plane; outbound only), sandbox (sandbox-exec jail),
#      updater (fast-forwards to GitHub main every 5 minutes, runs the tests, restarts)
#   5. prints a status check
#
# Non-interactive (e.g. over SSH): pass --name and --url, and pipe the code with --code-stdin:
#   echo "$CODE" | scripts/setup-mac-worker.sh --name mac-mini --url https://... --code-stdin
# --uninstall stops and removes the three agents, revokes the token on the control plane, deletes it
# from the keychain, and removes ~/.config/research/worker.json. The checkout and venvs stay.
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BASE="${RESEARCH_BASE:-$HOME/research}"
CONF_DIR="${RESEARCH_CONF_DIR:-$HOME/.config/research}"
CONFIG="$CONF_DIR/worker.json"
SANDBOX_ROOT="$BASE/sandbox"
SANDBOX_VENV="$BASE/sandbox-venv"
ELAN_HOME_DIR="${ELAN_HOME:-$HOME/.elan}"
DEFAULT_URL="https://research-agent.tail726efa.ts.net"
AGENTS="worker sandbox updater"
NAME="" URL="" WITH_LEAN=0 SKIP_SANDBOX_LIBS=0 REREGISTER=0 START=1 UNINSTALL=0 CODE_STDIN=0

usage() { sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
  case "$1" in
    --name) NAME="${2:?--name needs a value}"; shift ;;
    --url) URL="${2:?--url needs a value}"; shift ;;
    --with-lean) WITH_LEAN=1 ;;
    --skip-sandbox-libs) SKIP_SANDBOX_LIBS=1 ;;
    --reregister) REREGISTER=1 ;;
    --code-stdin) CODE_STDIN=1 ;;
    --no-start) START=0 ;;
    --uninstall) UNINSTALL=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

say() { printf '\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\033[31m%s\033[0m\n' "$*" >&2; exit 1; }
ask() {  # ask VAR "prompt" default
  local reply
  read -r -p "$2 [$3]: " reply </dev/tty || true
  printf -v "$1" '%s' "${reply:-$3}"
}

[ "$(uname -s)" = Darwin ] || die "setup-mac-worker.sh is for macOS (launchd, sandbox-exec, keychain)."
CODE=""
if [ "$CODE_STDIN" = 1 ]; then
  # Read the one-time code first: installers below would otherwise consume stdin.
  IFS= read -r CODE || true
  exec </dev/null
  if [ "$UNINSTALL" = 0 ] && { [ -z "$NAME" ] || [ -z "$URL" ]; }; then die "--code-stdin needs --name and --url"; fi
fi
UID_NUM="$(id -u)"
LAUNCH_DIR="$HOME/Library/LaunchAgents"
label() { echo "com.alphainertia.research.$1"; }

stop_agent() {
  local l; l="$(label "$1")"
  launchctl bootout "gui/$UID_NUM/$l" 2>/dev/null || true
  # bootout returns before the job is gone; bootstrapping too early fails with error 5.
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    launchctl print "gui/$UID_NUM/$l" >/dev/null 2>&1 || break
    sleep 1
  done
}

if [ "$UNINSTALL" = 1 ]; then
  say "Uninstalling the worker"
  if [ -x "$APP_DIR/.venv/bin/research-worker" ] && [ -f "$CONFIG" ]; then
    "$APP_DIR/.venv/bin/research-worker" --config "$CONFIG" deregister || true
  fi
  for svc in $AGENTS; do
    stop_agent "$svc"
    rm -f "$LAUNCH_DIR/$(label "$svc").plist"
  done
  rm -f "$CONFIG"
  echo "Removed the launchd agents, the keychain token, and $CONFIG. The checkout at $APP_DIR is kept."
  exit 0
fi

say "Homebrew"
if ! command -v brew >/dev/null; then
  for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do [ -x "$b" ] && eval "$("$b" shellenv)" && break; done
fi
if ! command -v brew >/dev/null; then
  echo "Installing Homebrew (it asks for your password)."
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
  eval "$(/opt/homebrew/bin/brew shellenv 2>/dev/null || /usr/local/bin/brew shellenv)"
fi
command -v git >/dev/null || die "git is required: xcode-select --install"

say "uv and Python"
command -v uv >/dev/null || brew install uv
UV="$(command -v uv)"
"$UV" python install 3.14 3.12

say "Tailscale"
TS=""
for t in "$(command -v tailscale 2>/dev/null || true)" /Applications/Tailscale.app/Contents/MacOS/Tailscale; do
  [ -n "$t" ] && [ -x "$t" ] && TS="$t" && break
done
if [ -z "$TS" ]; then
  brew install --cask tailscale
  TS=/Applications/Tailscale.app/Contents/MacOS/Tailscale
  open -a Tailscale || true
fi
ts_running() { "$TS" status --json 2>/dev/null | grep -q '"BackendState": *"Running"'; }
if ! ts_running; then
  echo "This Mac is not on the tailnet. Log in with the same Tailscale account as the droplet."
  [ "$CODE_STDIN" = 1 ] || "$TS" up || true
  for _ in $(seq 1 30); do ts_running && break; sleep 2; done
  ts_running || die "Tailscale is not connected. Run: $TS up   then run this script again."
fi
echo "on the tailnet as $("$TS" status --json | sed -n 's/.*"DNSName": *"\([^"]*\)".*/\1/p' | head -n 1)"

say "Python environment in $APP_DIR"
cd "$APP_DIR"
"$UV" sync --locked
mkdir -p "$APP_DIR/state/logs" "$SANDBOX_ROOT" "$CONF_DIR"
chmod 700 "$CONF_DIR"

say "Sandbox Python 3.12 venv at $SANDBOX_VENV"
[ -x "$SANDBOX_VENV/bin/python" ] || "$UV" venv --quiet -p 3.12 "$SANDBOX_VENV"
[ "$SKIP_SANDBOX_LIBS" = 1 ] || "$UV" pip install --quiet -p "$SANDBOX_VENV/bin/python" -r "$APP_DIR/sandbox/requirements.txt"

LEAN_FLAG=""
if [ "$WITH_LEAN" = 1 ]; then
  say "Lean toolchain and prebuilt Mathlib (large download)"
  if [ ! -x "$ELAN_HOME_DIR/bin/elan" ]; then
    curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
      | sh -s -- -y --no-modify-path --default-toolchain none
  fi
  (cd "$APP_DIR/sandbox/lean" && "$ELAN_HOME_DIR/bin/lake" exe cache get && "$ELAN_HOME_DIR/bin/lake" build)
fi
[ -x "$ELAN_HOME_DIR/bin/lake" ] && LEAN_FLAG="--lean"

say "Control plane"
prev_url="" prev_name=""
if [ -f "$CONFIG" ]; then
  prev_url="$(sed -n 's/.*"control_url": *"\([^"]*\)".*/\1/p' "$CONFIG")"
  prev_name="$(sed -n 's/.*"name": *"\([^"]*\)".*/\1/p' "$CONFIG")"
fi
[ -n "$URL" ] || ask URL "Control-plane URL" "${prev_url:-$DEFAULT_URL}"
[ -n "$NAME" ] || ask NAME "Worker name" "${prev_name:-mac-mini}"
case "$NAME" in *[!a-z0-9-]*|-*|"") die "worker name: lowercase letters, digits and dashes";; esac
curl -fsS --max-time 15 "$URL/healthz" >/dev/null \
  || die "cannot reach $URL/healthz over the tailnet. Is the droplet up and 'tailscale serve' on?"

say "Registration"
reg_args=(--config "$CONFIG" register --url "$URL" --name "$NAME" --app-dir "$APP_DIR"
          --state-dir "$APP_DIR/state/worker" --sandbox-root "$SANDBOX_ROOT")
[ -n "$LEAN_FLAG" ] && reg_args+=("$LEAN_FLAG")
[ "$REREGISTER" = 1 ] && reg_args+=(--force)
if [ "$CODE_STDIN" = 1 ]; then
  printf '%s\n' "$CODE" | "$APP_DIR/.venv/bin/research-worker" "${reg_args[@]}"
else
  "$APP_DIR/.venv/bin/research-worker" "${reg_args[@]}" </dev/tty
fi

say "launchd agents"
mkdir -p "$LAUNCH_DIR"
render() {
  sed -e "s#@APP_DIR@#$APP_DIR#g" -e "s#@SANDBOX_ROOT@#$SANDBOX_ROOT#g" -e "s#@SANDBOX_VENV@#$SANDBOX_VENV#g" \
      -e "s#@ELAN_HOME@#$ELAN_HOME_DIR#g" -e "s#@HOME@#$HOME#g" -e "s#@CONF_DIR@#$CONF_DIR#g" -e "s#@UV@#$UV#g" "$1"
}
for svc in $AGENTS; do
  l="$(label "$svc")" target="$LAUNCH_DIR/$(label "$svc").plist"
  render "$APP_DIR/deploy/home/launchd/$l.plist" > "$target.new"
  plutil -lint -s "$target.new"
  mv "$target.new" "$target"
  [ "$START" = 1 ] || continue
  stop_agent "$svc"
  ok=0
  for _ in 1 2 3 4 5; do
    if launchctl bootstrap "gui/$UID_NUM" "$target" 2>/dev/null; then ok=1; break; fi
    sleep 2
  done
  [ "$ok" = 1 ] || die "could not start $l (launchctl bootstrap kept failing)"
done

say "Status"
for svc in $AGENTS; do
  if launchctl print "gui/$UID_NUM/$(label "$svc")" >/dev/null 2>&1; then state=loaded; else state="not loaded"; fi
  printf '%-15s %s\n' "agent $svc" "$state"
done
if [ "$START" = 1 ]; then
  for _ in $(seq 1 15); do
    "$APP_DIR/.venv/bin/research-worker" --config "$CONFIG" status >/dev/null 2>&1 && break
    sleep 2
  done
fi
"$APP_DIR/.venv/bin/research-worker" --config "$CONFIG" status || true
cat <<EOF

Logs: $APP_DIR/state/logs/{worker,sandbox,updater,update}.log
On the dashboard, Execution -> "Run next epoch on" -> $NAME. Remove: $0 --uninstall
The login keychain must be unlocked for the worker to read its token: keep this user logged in
(System Settings -> Users & Groups -> automatic login) so the agents run after a reboot.
EOF
