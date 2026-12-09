#!/usr/bin/env bash
# DigitalOcean provisioning for the agent droplet, the sandbox droplet, their firewalls, and Spaces.
# Default is a dry run that prints every command and its monthly price. Nothing paid is created
# unless --yes is passed, and that is Illya's call.
#
#   deploy/digitalocean/provision.sh plan
#   deploy/digitalocean/provision.sh droplets --yes        # creates both droplets (billed monthly)
#   deploy/digitalocean/provision.sh firewall-sandbox --yes  # after the sandbox's first boot finishes
#   deploy/digitalocean/provision.sh spaces --yes          # Spaces subscription ($5/month) + bucket
set -euo pipefail

cmd="${1:-plan}"; shift || true
YES=0
for a in "$@"; do [ "$a" = "--yes" ] && YES=1; done

HERE="$(cd "$(dirname "$0")" && pwd)"
REGION="${DO_REGION:-nyc3}"
IMAGE="${DO_IMAGE:-ubuntu-24-04-x64}"
# The scope doc prices a $96 Basic 16 GiB / 8 vCPU droplet. That slug was not offered to this account on
# 2026-12-09; s-8vcpu-16gb-amd ($112) is the nearest match. Override with DO_AGENT_SIZE.
AGENT_SIZE="${DO_AGENT_SIZE:-s-8vcpu-16gb-amd}"
SANDBOX_SIZE="${DO_SANDBOX_SIZE:-s-4vcpu-8gb}"
SSH_KEY="${DO_SSH_KEY_FINGERPRINT:-}"
BUCKET="${SPACES_BUCKET:-alpha-inertia-research}"

run() {
  echo "+ $*"
  if [ "$YES" = 1 ]; then "$@"; fi
}

price() { doctl compute size list --format Slug,PriceMonthly --no-header 2>/dev/null | awk -v s="$1" '$1==s {print "$"$2"/month"}'; }

need_key() {
  if [ -z "$SSH_KEY" ]; then
    echo "Set DO_SSH_KEY_FINGERPRINT (doctl compute ssh-key list) so you can log in to the droplets." >&2
    if [ "$YES" = 1 ]; then exit 1; fi
  fi
  return 0
}

case "$cmd" in
  plan)
    echo "Region $REGION, image $IMAGE"
    echo "Agent droplet   $AGENT_SIZE   $(price "$AGENT_SIZE")"
    echo "Sandbox droplet $SANDBOX_SIZE $(price "$SANDBOX_SIZE")"
    echo "Spaces          subscription \$5/month (250 GiB, 1 TiB outbound)"
    echo
    YES=0 "$0" droplets
    YES=0 "$0" firewall-sandbox
    YES=0 "$0" spaces
    ;;
  droplets)
    need_key
    run doctl compute droplet create research-agent --region "$REGION" --image "$IMAGE" --size "$AGENT_SIZE" \
      ${SSH_KEY:+--ssh-keys "$SSH_KEY"} --user-data-file "$HERE/cloud-init-agent.yaml" \
      --tag-names research,research-agent --enable-monitoring --wait
    run doctl compute droplet create research-sandbox --region "$REGION" --image "$IMAGE" --size "$SANDBOX_SIZE" \
      ${SSH_KEY:+--ssh-keys "$SSH_KEY"} --user-data-file "$HERE/cloud-init-sandbox.yaml" \
      --tag-names research,research-sandbox --enable-monitoring --wait
    run doctl compute firewall create --name research-agent-fw --tag-names research-agent \
      --inbound-rules "protocol:tcp,ports:22,address:0.0.0.0/0,address:::/0 protocol:udp,ports:41641,address:0.0.0.0/0" \
      --outbound-rules "protocol:tcp,ports:all,address:0.0.0.0/0,address:::/0 protocol:udp,ports:all,address:0.0.0.0/0,address:::/0 protocol:icmp,address:0.0.0.0/0"
    ;;
  firewall-sandbox)
    # Deny-all egress: no outbound rules at all. Inbound SSH only from droplets tagged research-agent.
    run doctl compute firewall create --name research-sandbox-fw --tag-names research-sandbox \
      --inbound-rules "protocol:tcp,ports:22,tag:research-agent"
    ;;
  spaces)
    echo "Spaces buckets are created through the S3 API. Create a scoped key first:"
    run doctl spaces keys create research-service --grants "bucket=$BUCKET;permission=readwrite"
    echo "Then, with that key exported as AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY:"
    run aws s3api create-bucket --bucket "$BUCKET" --endpoint-url "https://$REGION.digitaloceanspaces.com" --acl private
    ;;
  *)
    sed -n '2,10p' "$0"; exit 2 ;;
esac
