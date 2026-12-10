#!/usr/bin/env bash
# Pull the audit log's nightly export from the droplet into a second location, then verify it.
# Runs on Illya's Mac (launchd, com.alphainertia.research.audit-archive). The droplet side is a
# read-only rrsync account, and existing files here are never overwritten (--ignore-existing, then read-only),
# so a compromised droplet cannot rewrite what was already archived. Verification runs from a copy of
# src/research/audit next to this script (installed with it), not from a git checkout that may change.
#   AUDIT_ARCHIVE_DEST=/path/to/archive deploy/audit/archive-pull.sh
# Install: dir=~/.local/share/research-audit; mkdir -p $dir/src/research
#          cp deploy/audit/archive-pull.sh deploy/audit/requirements.in $dir/
#          cp -R src/research/__init__.py src/research/audit $dir/src/research/
set -euo pipefail

HOST="${AUDIT_ARCHIVE_HOST:-research-archive@100.117.5.22}"
KEY="${AUDIT_ARCHIVE_KEY:-$HOME/.ssh/research_archive}"
DEST="${AUDIT_ARCHIVE_DEST:?set AUDIT_ARCHIVE_DEST}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="${AUDIT_ARCHIVE_SRC:-$HERE/src}"
[ -d "$SRC/research/audit" ] || SRC="$(cd "$HERE/../.." && pwd)/src"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"

mkdir -p "$DEST"
# macOS's rsync has no --chmod; archived files are made read-only right after.
rsync -rt --ignore-existing \
  -e "ssh -i $KEY -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new" "$HOST:" "$DEST/"
chmod a-w "$DEST"/chat-log-*.jsonl.gz "$DEST"/checkpoints-*.json 2>/dev/null || true

# Pin the checkpoint key the first time; afterwards every bundle must be signed by it.
pin="$DEST/CHECKPOINT_KEY.pub"
if [ ! -f "$pin" ]; then
  latest=$(ls -1 "$DEST"/checkpoints-*.json 2>/dev/null | tail -n 1)
  [ -n "$latest" ] && python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["public_key"])' "$latest" > "$pin"
  [ -f "$pin" ] && chmod 444 "$pin"
fi

out="$DEST/verify-latest.txt"
rm -f "$out"
if PYTHONPATH="$SRC" "$UV" run --quiet --no-project --python 3.12 --with-requirements "$HERE/requirements.in" \
    python -m research.audit.cli verify --export "$DEST" --key-file "$pin" > "$out" 2>&1; then
  echo "$(date -u +%FT%TZ) archive verified" >> "$out"
else
  echo "$(date -u +%FT%TZ) ARCHIVE VERIFICATION FAILED" >> "$out"
  exit 1
fi
