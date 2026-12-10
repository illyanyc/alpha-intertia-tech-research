#!/usr/bin/env bash
# One-time Slack setup for the audit mirror. Run on the droplet:
#   ssh -t root@100.117.5.22 research-audit-slack-setup
# It prints a link that creates the Slack app from deploy/audit/slack-manifest.json (Socket Mode, private
# channels only), then asks for the two tokens with hidden input, checks them against Slack, and writes
# them to /etc/research-audit/slack.env (root, mode 600; the mirror gets it as a systemd credential).
# Tokens never reach the command line, the terminal, a log, or the research user.
set -euo pipefail

ENV_FILE=/etc/research-audit/slack.env
MANIFEST=/opt/research-audit/current/deploy/audit/slack-manifest.json
DEFAULT_INVITE=U04GSK4B9LP

[ "$(id -u)" -eq 0 ] || { echo "run as root" >&2; exit 1; }

link=$(python3 -c 'import json, sys, urllib.parse
print("https://api.slack.com/apps?new_app=1&manifest_json=" + urllib.parse.quote(json.dumps(json.load(open(sys.argv[1])))))' \
  "$MANIFEST")

cat <<EOF
1. Open this link, choose the workspace, click Create, then "Install to Workspace" and Allow:

$link

2. On "OAuth & Permissions", copy the Bot User OAuth Token (xoxb-...).
3. On "Basic Information" > "App-Level Tokens", Generate a token with scope connections:write (xapp-...).
EOF

read -rsp "Bot token (xoxb-..., hidden): " bot; echo
read -rsp "App-level token (xapp-..., hidden; Enter to skip Socket Mode): " app; echo
[[ "$bot" == xoxb-* ]] || { echo "that is not a bot token (xoxb-)" >&2; exit 1; }
[[ -z "$app" || "$app" == xapp-* ]] || { echo "that is not an app-level token (xapp-)" >&2; exit 1; }

# The token goes to Python on stdin, never on argv or in the environment.
check() {
  python3 -c 'import json, sys, urllib.request
token, method = sys.stdin.read(), sys.argv[1]
req = urllib.request.Request("https://slack.com/api/" + method, method="POST", data=b"",
                             headers={"Authorization": "Bearer " + token})
data = json.load(urllib.request.urlopen(req, timeout=20))
if not data.get("ok"):
    sys.exit(f"Slack refused the token: {data.get(\"error\")}")
print(data.get("team") or "socket mode ok")' "$1"
}
team=$(printf '%s' "$bot" | check auth.test)
[ -z "$app" ] || printf '%s' "$app" | check apps.connections.open >/dev/null
echo "Workspace: $team"

read -rp "Slack member ID to add to every audit channel [$DEFAULT_INVITE]: " invite
invite="${invite:-$DEFAULT_INVITE}"
[[ "$invite" =~ ^[UW][A-Z0-9]+(,[UW][A-Z0-9]+)*$ ]] || { echo "member IDs look like U0123ABC" >&2; exit 1; }

umask 077
tmp=$(mktemp "$(dirname "$ENV_FILE")/.slack.env.XXXXXX")
printf 'SLACK_BOT_TOKEN=%s\nSLACK_APP_TOKEN=%s\nAUDIT_SLACK_INVITE=%s\n' "$bot" "$app" "$invite" > "$tmp"
chown root:root "$tmp"
chmod 600 "$tmp"
mv "$tmp" "$ENV_FILE"
unset bot app
systemctl restart research-audit-mirror.service
echo "Saved. The mirror restarted and is posting the backlog; check #audit-index in $team."
