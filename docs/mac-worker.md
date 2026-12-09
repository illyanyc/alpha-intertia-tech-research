# Mac worker: run epochs on the Mac mini

Every epoch runs on an **execution target**. `cloud` is the DigitalOcean control plane itself (the
default). A **worker** is any other machine you register, such as the Mac mini. The dashboard picks
the target. Everything else (the queue, the spend ledger, records, the citation agent, the library)
stays on the control plane.

## How it works

- **Queue.** `POST /epochs` puts the epoch in the control plane's queue, one at a time as before. If
  its target is a worker, the dispatcher writes a job to `state/workers.sqlite` and waits for it.
- **Pull, not push.** The worker polls `POST /worker/claim` over Tailscale (outbound HTTPS to
  `https://research-agent.tail726efa.ts.net`). Nothing listens on the Mac.
- **Leases.** A claim is a lease, 90 s by default, which the worker renews every 30 s. If the lease
  expires (the worker died or lost the network), the job goes back to the queue. After two lost leases,
  or when the worker is offline for 2 minutes, revoked, or reports a failure, the control plane takes
  the job back and runs it on cloud under the same epoch id. Turn this off with the dashboard's
  fallback checkbox, and the job waits for its worker instead.
- **Same runner, local sandbox.** The worker runs the same `EpochRunner` as cloud. The Lean and
  notebook gates run in this Mac's own jail: `research-sandbox-worker --backend sandbox-exec`, with
  network denied, reads limited to system paths and toolchains, and writes limited to the job directory.
- **The ledger stays central.** The worker holds no provider or Turbopuffer key. Every model call
  goes to `POST /worker/leases/{lease}/model`, where the control plane reserves it against its own
  ledger, calls the provider, and settles it. Ledger holds, budget reads, store searches, memory,
  discovery, handoff conversations, the citation check, and the Lean batch queue go through the same
  lease. A cap reached on the control plane comes back as HTTP 402 and ends the epoch with outcome
  `budget`, exactly as on cloud. Starting the same epoch id twice (a retry, or a fallback to cloud)
  counts it once.
- **Progress.** Stage events, completions with their thinking (as the provider returned it), and
  `research.*` log lines stream to `/worker/leases/{lease}/events` and appear in the dashboard's Live
  panel, tagged with the worker's name. At the end the worker uploads the record, manifest, trace, and
  notebook. The control plane stores them in `state/records` and `state/traces` like any other epoch,
  with `spec.target` set to the worker.
- **Cancel.** "Cancel running" asks the worker to cancel at its next renewal. The worker still
  uploads the record of what ran.

| Credential | Where it lives |
| --- | --- |
| Worker token (`rw_…`) | The Mac's login keychain, service `com.alphainertia.research.worker`, account = worker name. The control plane stores only its SHA-256. |
| Registration code | Nowhere. It is one-time, expires after 15 minutes, and is typed into a hidden prompt. |
| `~/.config/research/worker.json` | Control-plane URL, worker name, and paths. Nothing secret. |

## Set up the Mac mini

On the Mac mini, logged in as the user that will run the worker:

```bash
git clone https://github.com/illyanyc/alpha-intertia-tech-research.git ~/research/app
cd ~/research/app
scripts/setup-mac-worker.sh            # add --with-lean for Lean + Mathlib (several GB)
```

The script checks for, or installs, Homebrew, uv, Python 3.14 (and 3.12 for the sandbox), and
Tailscale. If the Mac is not on the tailnet yet it runs `tailscale up`. It then asks for:

1. **Control-plane URL**: press Enter for `https://research-agent.tail726efa.ts.net`.
2. **Worker name**: press Enter for `mac-mini`.
3. **Registration code**: on the dashboard, under **Execution**, type the name and click
   **Registration code**. Paste the code at the prompt (the input is hidden).

It then installs three launchd agents (`com.alphainertia.research.worker`, `.sandbox`, `.updater`)
and prints a status check:

```
control plane   ok        https://research-agent.tail726efa.ts.net
keychain token  ok
registration    ok        mac-mini (w_…)
heartbeat       online   last 2s ago
sandbox         sandbox-exec   lean no   cpu 12.0%   ram 9100/16384 MB   rev 1a2b3c4d5e6f
```

Finally, on the dashboard, set **Execution → Run next epoch on** to `mac-mini`. To send just one
epoch there, use **Start an epoch → Run on** instead.

Run the script again at any time; it is idempotent. A valid registration is kept, so it does not ask
for a new code. Flags:

- `--reregister`: get a new token even though the current one works.
- `--name`, `--url`: skip the prompts.
- `--code-stdin` (with `--name` and `--url`): read the registration code from stdin, for a run over SSH with no terminal.
- `--uninstall`: stop and remove the agents, revoke the token on the control plane, delete it from
  the keychain, and remove `worker.json`. The checkout and venvs are kept.

Keep the user logged in (System Settings → Users & Groups → automatic login). LaunchAgents run only
in a login session, and the worker reads its token from the login keychain.

## Updates

The updater agent runs `deploy/update.sh` every 5 minutes. It fast-forwards to `origin/main`, runs
`uv sync` and the offline tests, then restarts the worker and the sandbox. If the tests fail, it rolls
back. On restart the worker finishes its running epoch before it exits (`ExitTimeOut` is 3 hours).

## Day to day

```bash
.venv/bin/research-worker status                 # control plane, token, heartbeat, CPU/RAM
tail -f state/logs/worker.log                    # the worker; sandbox.log, update.log beside it
launchctl kickstart -k gui/$(id -u)/com.alphainertia.research.worker   # restart it
```

The dashboard's **Execution** panel lists each worker with its online status, last heartbeat, CPU,
RAM, sandbox, Lean, git revision, and running epoch. **Revoke** invalidates the token immediately, and
any epoch the worker holds goes back to the queue (and to cloud, since a revoked target always falls
back).

## API

| Route | Auth | Purpose |
| --- | --- | --- |
| `GET /execution` | dashboard | Default target, fallback setting, workers, recent jobs |
| `POST /execution/target` `{target}` | dashboard | "Run next epoch on" (`cloud` or a worker name) |
| `POST /execution/fallback` `{enabled}` | dashboard | Fall back to cloud when the worker is gone |
| `POST /workers/registration-code` `{name?}` | dashboard | One-time code, 15 minutes |
| `POST /workers/{id}/revoke` | dashboard | Revoke a worker |
| `POST /epochs` `{…, target?}` | dashboard | Per-epoch target override |
| `POST /worker/register` `{code, name}` | the code | Returns the worker token (once) |
| `POST /worker/heartbeat`, `/worker/claim`, `GET /worker/me`, `POST /worker/deregister` | worker token | |
| `POST /worker/leases/{lease}/…` | worker token + live lease | `renew`, `events`, `model`, `ledger/*`, `store/*`, `memory/*`, `discover`, `conversations`, `messages`, `citations/*`, `lean-batch`, `manifests`, `record`, `finish` |

The code is in `src/research/workers/` (registry, dispatcher, routes, client, agent, CLI). The tests,
in `tests/test_workers.py`, run a whole epoch through a worker against the API in process, with no
network.
