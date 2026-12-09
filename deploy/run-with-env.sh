#!/usr/bin/env bash
# Start a process with variables from one env file, and nothing else secret.
# Secrets never appear in launchd plists, systemd units, or the command line.
#   run-with-env.sh /path/to/service.env -- uv run research-api
set -euo pipefail

env_file="$1"; shift
[ "${1:-}" = "--" ] && shift

if [ ! -r "$env_file" ]; then
  echo "env file not readable: $env_file" >&2
  exit 78
fi
# GNU stat first: on Linux `stat -f` means filesystem status and would not fail.
perm=$(stat -c '%a' "$env_file" 2>/dev/null || stat -f '%Lp' "$env_file")
case "$perm" in
  600|400) ;;
  # systemd LoadCredential hands the unit a 440 copy inside its private credentials directory.
  440) case "$env_file" in "${CREDENTIALS_DIRECTORY:-/nonexistent}"/*) ;; *)
         echo "refusing $env_file: permissions $perm (want 600)" >&2; exit 78 ;; esac ;;
  *) echo "refusing $env_file: permissions $perm (want 600)" >&2; exit 78 ;;
esac

set -a
# shellcheck disable=SC1090
. "$env_file"
set +a
exec "$@"
