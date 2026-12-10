#!/usr/bin/env bash
# The scheduler's weekly eval: deploy/run-evals.sh <report path>.
# On the agent droplet the scheduler holds no provider keys, so the run is the research-eval@<date>
# unit (it loads /etc/research/service.env itself); elsewhere (the home machine) it runs here with the
# user's env file. Either way: eval caps, its own state dir, the report at <report path>.
set -euo pipefail

out="$1"
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
name="$(basename "$out" .json)"

if [ -f /etc/systemd/system/research-eval@.service ]; then
  [ "$out" = "$APP_DIR/state/autonomy/evals/$name.json" ] || { echo "unexpected report path $out" >&2; exit 2; }
  [[ "$name" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || { echo "report name is not a date: $name" >&2; exit 2; }
  exec systemctl start --wait "research-eval@$name.service"
fi
exec /bin/bash "$APP_DIR/deploy/run-with-env.sh" "${RESEARCH_ENV_FILE:-$HOME/.config/research/service.env}" -- \
  /usr/bin/env RESEARCH_STATE_DIR=state/eval-nightly "$APP_DIR/.venv/bin/research-evals" \
  --cases evals/cases.json --heldout evals/heldout.json --caps config/eval-caps.toml --out "$out"
