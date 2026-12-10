# Setup guide

How to bring the research system up: first on the home machine, then (optionally) on DigitalOcean,
with Modal as an optional burst backend. Each section separates **what Illya must do** (accounts,
keys, money, approvals) from **what the scripts do**.

Secrets come only from environment files that live outside the repository. `.env.example` lists
names only. Nothing in git, in a PR, in a log, or in a notebook holds a key: the service reads keys
once, keeps them inside the model-client and Turbopuffer objects, and removes them from its process
environment so no child process can inherit them.

## At a glance

| Step | Illya | Scripts |
|---|---|---|
| Turbopuffer | Rotate the key that was pasted in chat; pick a region | Namespaces are created on first write; `POST /warm` warms them |
| Model providers | Create an Anthropic key and a Modal Model API key; confirm prices and caps | Reserve spend before every call; refuse epochs until confirmed |
| Home machine | Wake it, `tailscale up`, enable Remote Login, authorize the laptop's SSH key | `deploy/home/install.sh` installs, configures launchd, and starts everything |
| DigitalOcean (optional) | Approve the monthly cost; run `provision.sh ... --yes`; write the droplet env files | cloud-init installs the service, sandbox, Lean, and auto-update |
| Modal (optional) | Create an account and token; approve usage billing | `modal deploy deploy/modal/modal_app.py` |
| GitHub | Add Actions secrets and variables; turn on branch protection | CI, the gitleaks scan, the HEADER guard, the prompt gate, and deploy-on-push |

## 1. Turbopuffer

**Illya must do**

1. **Rotate the key that was pasted in chat.** Treat it as compromised. In the Turbopuffer dashboard,
   create a new API key, then delete the old one. Don't paste the new one into chat, an issue, or a PR.
2. Pick a region near where the agents run (`TURBOPUFFER_REGION`, for example `gcp-us-central1` or
   an `aws-us-east-*` region near DigitalOcean `nyc3`; use the names from Turbopuffer's region list).
   The region is still an open decision in the scope doc. The code defaults to `gcp-us-central1`.
3. Put the key in the env file on each host that runs the service:
   - home machine: `~/.config/research/service.env` → `TURBOPUFFER_API_KEY=...`
   - agent droplet: `/etc/research/service.env` (root-owned, mode 600)
   - GitHub Actions secret `TURBOPUFFER_API_KEY` (only the prompt gate uses it)
4. Stay on the Launch plan, unpinned. Pinning has a 128 GB floor; don't pin until a measured cold
   start hurts.

**What the scripts and service do**

- Namespaces: corpus `negative-energy` → namespace `negative-energy`, corpus `quantum` → namespace
  `quantum-compute`, plus `agent-memory` for one lesson per epoch. Turbopuffer creates a namespace
  on its first write; nothing has to be created by hand. Set `TPUF_NAMESPACE_PREFIX=staging-` to run
  a separate copy.
- Schema on first write: `[768]f16` vectors with cosine distance, BM25 on `text` and `title`.
- `POST /warm` (and the dashboard) calls `hint_cache_warm` on all three namespaces at session start.
- Ingest is a separate Python 3.12 worker that posts already-embedded rows to `POST /items`. Loading
  the corpora is not part of this setup.

## 2. Model providers and spend

**Illya must do**

1. Create an Anthropic API key (`ANTHROPIC_API_KEY`) and put it in the same `service.env`. Never put it
   in the reviewer's env file. Gemini and OpenAI were dropped on 2026-12-09.
   The Kimi, DeepSeek, and GLM tiers run on Modal Model APIs (per token, zero data retention: Modal
   does not store prompts or responses and does not train on them). In Modal:
   - Create a Proxy Token (Settings -> Proxy Tokens, or `modal workspace proxy-tokens create`). Model
     APIs accept only a Proxy Token (`wk-...` / `ws-...`); the account token from `modal token new` does
     not work. Put it in `MODAL_PROXY_TOKEN_ID` / `MODAL_PROXY_TOKEN_SECRET`.
   - Create one Model API per model (dashboard, or
     `modal endpoint create --shared --model moonshotai/Kimi-K3.1-Pro`, then the same for
     `deepseek-ai/DeepSeek-V4.1-Flash-1017` and `zai-org/GLM-5.3`), and copy each service URL into
     `MODAL_MODEL_API_URLS` as `model=url` pairs.
   - Set a workspace budget: Model API tokens are billed from the first request and the Starter plan's
     $30 credit does not cover them.
2. Check `config/prices.toml`. Each model id comes from the installed SDKs' model lists, and each
   price comes from the scope doc's rate card, which names price lines rather than model ids. Confirm
   each pairing against the provider's price page, then set `confirmed = true`.
3. Set the dollar caps in `config/caps.toml` (`epoch_usd`, `day_usd`, `month_usd`, `epochs_per_day`)
   and set `confirmed = true`. The shipped values are placeholders.
4. Commit both changes through a normal PR. **Until both files say `confirmed = true`, no epoch starts.**

**What the service does**

- Before every provider call, under one lock, it reserves `input tokens x input price + max_tokens x
  output price` against the epoch, day, and month caps, then settles to the actual cost.
- A reply that stops at its output limit (`max_tokens` from Anthropic, `length` from Modal's Chat
  Completions), or that has only reasoning and no answer, is retried once with a raised limit: the
  tokens it used plus a full answer budget, at least double, never above the model's real limit in
  `[output_limits]` (`config/models.toml`). The retry takes a new reservation, so the caps still hold;
  if the caps refuse it, the cut-off reply is returned and the JSON repair or the agent's own check
  handles it. Claude 5.x thinks adaptively inside `max_tokens` (it cannot be capped separately), so a
  route can add `reasoning_tokens` on top of its answer budget. Every limit hit and every escalated
  retry is a row in the spend ledger (`stop_reason`, `truncated`, `reasoning_tokens`, `escalated`),
  listed per epoch at `/epochs/{id}/truncations` and in the epoch view under "Output limits".
- The dashboard can lower caps for the running process and never raise them. The reviewer can't
  touch them.
- `config/models.toml` routes each agent to a model. Every routed model must have a price.

## 3. Home machine (run here first)

The home server is the Mac on the tailnet at `100.101.232.30` (`illyas-server`). On 2026-12-09
Tailscale showed it offline (last seen 12 days earlier), and SSH from the laptop timed out.

**Illya must do**

1. Wake the machine and make sure Tailscale is running and logged in (`tailscale up`, or open the app).
2. Turn on Remote Login: System Settings → General → Sharing → Remote Login.
3. Authorize the laptop's key: append the laptop's `~/.ssh/id_ed25519.pub` to the server's
   `~/.ssh/authorized_keys`.
4. Check from the laptop: `ssh 100.101.232.30 'sw_vers; sysctl -n hw.ncpu hw.memsize; df -h /'`.
5. After the install, fill the keys in `~/.config/research/service.env` (sections 1 and 2).

**What the scripts do** (`deploy/home/install.sh`, no sudo, safe to re-run)

```bash
ssh 100.101.232.30
git clone https://github.com/illyanyc/alpha-intertia-tech-research.git ~/research/app
~/research/app/deploy/home/install.sh            # add --with-lean (several GB) and --with-embedder when wanted
```

1. Checks for `git` and `uv` (installs `uv` with Homebrew if it's missing), then installs Python 3.14 and 3.12 with uv.
2. Clones or reuses `~/research/app`, runs `uv sync --locked`, and runs the offline test suite.
3. Creates `~/.config/research/service.env` and `reviewer.env` (mode 600). It generates
   `RESEARCH_API_TOKEN` (the dashboard token) and `RESEARCH_REVIEWER_TOKEN` and leaves the
   provider and Turbopuffer keys blank. Existing files are never overwritten.
4. Builds the sandbox's Python 3.12 venv (NumPy, SciPy, QuTiP, Qiskit Aer, OMPython).
   `--with-lean` installs elan and downloads the prebuilt Mathlib for `sandbox/lean` (pinned to v4.36.0).
5. Installs launchd agents in `~/Library/LaunchAgents`:
   - `com.alphainertia.research.api`: the service on `127.0.0.1:8710`, started through `deploy/run-with-env.sh`
   - `com.alphainertia.research.sandbox`: the job worker. It holds no secrets and runs each job under
     `sandbox-exec` (deny by default, no network, writes only to the job's work dir)
   - `com.alphainertia.research.reviewer`: holds only the reviewer token
   - `com.alphainertia.research.updater`: `deploy/update.sh` every 5 minutes (auto-update from GitHub)
   - `com.alphainertia.research.embedder` with `--with-embedder`: the query embedder on `127.0.0.1:8711`
   On Linux the same services are installed as systemd user units with the `bwrap` sandbox.
6. Dashboard: `ssh -L 8710:127.0.0.1:8710 100.101.232.30`, then open `http://127.0.0.1:8710/` and
   paste the token (`grep RESEARCH_API_TOKEN ~/.config/research/service.env` on the server).

**Auto-update from GitHub.** `deploy/update.sh` fetches `origin/main` and refuses anything that isn't
a fast-forward or that would overwrite local edits to tracked files. It then runs `uv sync --locked`
and the offline tests. Services restart only if the tests pass; otherwise the checkout goes back to
the previous commit. Logs go to `~/research/app/state/logs/update.log`.
On the agent droplet it also installs changed unit files from `deploy/digitalocean/systemd/` through
the root-owned `/usr/local/sbin/research-install-units` (source: `deploy/digitalocean/install-units.sh`;
re-install it by hand when it changes). The helper takes only committed `research-*` units and refuses
any that would run as root, then reloads systemd. The scheduler's weekly eval runs as the
`research-eval@<date>` unit, which holds the provider keys the scheduler never sees; a polkit rule
(`50-research-eval.rules`) lets the scheduler start only that unit.
Graph jobs (the dashboard's "Build graph now", the scheduler's nightly concept run and crawl-triggered
rebuilds) run the same way, as `research-graph@<job id>` units, so a deploy restarting the API does not
kill a build; `50-research-graph.rules` lets the `research` user start only those. Both polkit rules are
installed by cloud-init; on an existing droplet copy a changed rule to `/etc/polkit-1/rules.d/` by hand
(update.sh installs units, never polkit rules).

**What the home sandbox does and doesn't isolate.** On macOS each job runs under `sandbox-exec`.
A test that runs on macOS confirms a jailed notebook can't bind a socket, write outside its work dir,
or list `~/.ssh`. The worker process itself runs as Illya's user but is started without the env
file, so it holds no keys. The DigitalOcean layout (a separate droplet, bubblewrap, a deny-all egress
firewall) is the stronger boundary the scope doc asks for.

**Lean statement fidelity (comparator, second kernel).** Each Lean job carries `Solution.lean` (locked
statement + proof), `Challenge.lean` (the locked statement with `sorry`, written by the runner, never by
the prover), and `fidelity.json` (theorem names, permitted axioms). After `lake env lean`, the worker
runs `SANDBOX_COMPARATOR_CMD` and `SANDBOX_KERNEL2_CMD` when they are set, jailed, from the Lean
project. The placeholders `{work}`, `{lean}`, `{challenge}`, `{solution}`, and `{config}` are filled with
the jail's paths. Both tools ship with the Lean toolchain (`lake comparator` and `nanoda_bin` are bundled
since Lean 4.35), so `install.sh --with-lean` is all the home machine needs. The launchd and systemd-user
sandbox units point both variables at `sandbox/lean/checks/fidelity.py`, run by the sandbox venv's Python
inside the jail. It compiles and exports Challenge before Solution (exports restricted to the theorem's
dependency closure), runs `lake comparator` on the two exports, and runs nanoda on the solution's export.
nanoda must report a nonzero checked count, because it exits 0 on an empty export. `lake comparator` runs
with `--inadvisably-no-sandbox`, because its own sandbox is bwrap (Linux only), so the worker's jail is the
sandbox (no network, writes only to the job's work dir). Cost per claim on the home machine is about 30 s
(compile + exports + both checks). The DigitalOcean sandbox unit sets both too, and passes `--sandboxed`
so `lake comparator` keeps its own bwrap sandbox, nested inside the worker's jail (about 48 s for both
checks there). Code reaches that droplet only through `deploy/digitalocean/sync-sandbox.sh`, because it
has no egress. `config/verification.toml`
sets each check to `off`, `auto` (the default: run it when installed; a failure fails the claim; an
absent tool leaves the claim `unverified` in the claim ledger), or `required` (an absent tool fails the
claim).

## 3b. Mac worker (run epochs on the Mac mini)

Any epoch can run on a registered worker instead of the droplet, with the spend ledger kept on the
control plane. On the Mac mini: clone the repo, run `scripts/setup-mac-worker.sh`, and paste a
registration code from the dashboard's Execution panel. See [mac-worker.md](mac-worker.md).

## 4. DigitalOcean (ready to run, not created)

Nothing on DigitalOcean was created. `doctl` on the laptop is authenticated as
`illya@alphainertia.com`.

**Illya must do**

1. Approve the monthly cost. Prices as listed by `doctl` on 2026-12-09:
   - agent droplet: the scope doc's `$96` Basic 16 GiB / 8 vCPU size **was not offered to this
     account**. The nearest is `s-8vcpu-16gb-amd` at **$112/month** (or `s-4vcpu-16gb-amd` at $84
     with half the vCPUs). Set `DO_AGENT_SIZE` to choose.
   - sandbox droplet: `s-4vcpu-8gb`, **$48/month**.
   - Spaces: **$5/month** subscription (250 GiB storage, 1 TiB outbound).
   - The 32 GiB / 16 vCPU CPU-Optimized ingest size wasn't listed either; Modal `embed_batch` is the alternative.
2. API token: `doctl auth init` is already done on the laptop. For a new machine, create a token in
   the DigitalOcean control panel (API → Tokens) with write scope and run `doctl auth init`.
   The token is a `doctl` credential only. The service never reads it.
3. Pick or upload an SSH key and export its fingerprint: `doctl compute ssh-key list`, then
   `export DO_SSH_KEY_FINGERPRINT=...`. Only one key is on the account today (`viktor-ibkr-gateway`);
   upload Illya's own with `doctl compute ssh-key import`.
4. Run the plan and read it: `deploy/digitalocean/provision.sh plan` (prints commands and prices only).
5. Create: `provision.sh droplets --yes`. This creates the firewalls first: the agent droplet gets
   **no public inbound rules** (Tailscale needs only outbound traffic), and the sandbox accepts SSH only
   from the `research-agent` tag over the private network. Weekly backups are on for the agent droplet.
   The default region is `nyc2`: on 2026-12-09 `nyc3` offered neither 8 vCPU / 16 GiB size to this
   account. It's the same metro as the `nyc3` Spaces bucket.
6. Bootstrap SSH: `provision.sh bootstrap-open <your public IPv4> --yes` allows port 22 from that one
   address. On the agent droplet run `tailscale up --hostname=research-agent`, approve the login URL,
   then `tailscale serve --bg 8710` (HTTPS at `https://research-agent.<tailnet>.ts.net`, reachable by
   every tailnet device; Serve must first be enabled for the tailnet in the admin console) and
   `ufw delete allow 22/tcp`. Until Serve is on, `research-tailnet.socket` listens on the droplet's
   Tailscale IP only (`http://<tailscale IP>:8710`, set in the unit) and forwards to the API on
   loopback, which stays where the scheduler, reviewer and bulk worker reach it. Close the bootstrap rule with
   `provision.sh bootstrap-close <ip> --yes`. From then on SSH goes over Tailscale only; reach the
   sandbox with `ssh -J root@research-agent root@<sandbox private IP>`.
7. When the sandbox's first boot finishes (`cloud-init status --wait` on the droplet), lock its egress:
   `provision.sh firewall-sandbox --yes`.
8. On the agent droplet: generate an SSH key for the `research` user, add its public half to
   `/srv/sandbox/.ssh/authorized_keys` on the sandbox droplet, and pin the sandbox host key in
   `/srv/research/.ssh/known_hosts` (the transport uses `StrictHostKeyChecking=yes`). Write
   `/etc/research/service.env`, `reviewer.env` and `scheduler.env` (root, mode 600; contents below), then
   `sudo systemctl enable --now research-api research-reviewer research-scheduler`. Sign in from the
   laptop with `RESEARCH_URL=https://research-agent.<tailnet>.ts.net research-dashboard library`.
9. Spaces: `provision.sh spaces --yes` creates a key scoped to one bucket and prints the bucket command.
   The service doesn't upload to Spaces yet. Records and traces stay under `state/` on the droplet
   until a Spaces sink is added, so Spaces can wait.

**What the scripts do**

- `cloud-init-agent.yaml`: users `research` and `research-reviewer`; uv, Python 3.14 and 3.12; the
  checkout at `/srv/research/app`; the embedder venv; hardened systemd units (`ProtectSystem=strict`,
  keys passed with `LoadCredential`, the reviewer barred from `evals/heldout.json` and from the network
  beyond localhost); the 5-minute auto-update timer; ufw; Tailscale installed.
- `cloud-init-sandbox.yaml`: user `sandbox`; bubblewrap plus the AppArmor profile Ubuntu 24.04 needs
  for user namespaces; the 3.12 kernel venv; elan and the prebuilt Mathlib; the worker unit with
  `PrivateNetwork=yes`. After first boot the cloud firewall has **no outbound rules** and accepts SSH
  only from the `research-agent` tag.
- `.github/workflows/deploy.yml`: on a push to `main`, SSHes to the agent droplet and runs
  `deploy/update.sh --force-restart`. It's skipped until the `DEPLOY_HOST` variable is set.

`/etc/research/service.env` on the agent droplet:

```
TURBOPUFFER_API_KEY=
TURBOPUFFER_REGION=
ANTHROPIC_API_KEY=
MODAL_PROXY_TOKEN_ID=        # Modal Proxy Token (wk-...): Model APIs and the Leanstral batch
MODAL_PROXY_TOKEN_SECRET=    # (ws-...)
MODAL_MODEL_API_URLS=        # moonshotai/Kimi-K3.1-Pro=https://...,deepseek-ai/DeepSeek-V4.1-Flash-1017=https://...,zai-org/GLM-5.3=https://...
LEANSTRAL_URL=               # optional: the deployed Leanstral prove endpoint
RESEARCH_API_TOKEN=          # openssl rand -hex 24
RESEARCH_REVIEWER_TOKEN=     # openssl rand -hex 24, same value as reviewer.env
RESEARCH_BIND_HOST=127.0.0.1
RESEARCH_STATE_DIR=/srv/research/app/state
RESEARCH_REPO_DIR=/srv/research/app
SANDBOX_TRANSPORT=ssh
SANDBOX_SSH_HOST=sandbox@<sandbox droplet private IP>
SANDBOX_SSH_KEY=/srv/research/.ssh/id_ed25519
SANDBOX_REMOTE_ROOT=/srv/sandbox/jobs
EMBEDDER_URL=http://127.0.0.1:8711
```

`/etc/research/reviewer.env`: only `RESEARCH_REVIEWER_TOKEN=` and `RESEARCH_SERVICE_URL=http://127.0.0.1:8710`.

## 5. Modal (optional, ready to run, not deployed)

**Illya must do**

1. Create a Modal account (modal.com) and approve usage billing. Modal bills per second of compute.
2. On the laptop: `pip install modal && modal token new`. This stores the token in `~/.modal.toml`.
   It never goes into the repo or the service env.
3. Try it, then deploy: `modal run deploy/modal/modal_app.py::smoke`, then `modal deploy deploy/modal/modal_app.py`.

**What runs there**

- `sandbox_job`: notebook jobs in a Modal Sandbox with `block_network=True` and no secrets, using the
  same job contract as the sandbox droplet. Use it for bursts or when the $48 droplet is off. Lean
  stays on the droplet, because Mathlib is baked into that image.
- `embed_batch`: bulk embedding on the runbook stack (Python 3.12, `transformers==4.48.3`, fp32 ONNX),
  in place of keeping a $336/month CPU-Optimized droplet for a crawl.
- The agent service, its keys, the reviewer, and the dashboard never run on Modal.

**Leanstral 1.5 nightly batch (optional, off)**: `modal deploy deploy/modal/leanstral_app.py` puts
Leanstral on one H200 ($4.99/hour, 10-minute hard limit, scales to zero). Then set `LEANSTRAL_URL`
in `service.env` (it uses the same Proxy Token), set `[lean_batch] enabled = true` in
`config/models.toml`, and run `research-lean-batch` nightly. It sees only locked statements, and its
proofs count only after they compile on the sandbox droplet.

## 5b. The embedder (`EMBEDDER_URL`)

`EMBEDDER_URL` is the HTTP service that turns text (and figure or frame images) into the 768-d
vectors the corpora are indexed with: nomic-embed-text-v1.5 for text (`search_query:` prefix for
queries, `search_document:` for chunks) and nomic-embed-vision-v1.5 for images, in one shared space.
The service calls it for every search (query vector for the ANN half of hybrid search) and for ingest.
Without it, search falls back to BM25 only and ingest cannot run.

It runs on Modal (`deploy/modal/embedder_app.py`) in the `alphainertia` workspace: CPU only
(4 physical cores, 4 GiB), scales to zero after 2 idle minutes, at most 2 containers, weights baked into the image.
Every `/embed` call needs `Authorization: Bearer $EMBEDDER_TOKEN`; the token is in the Modal Secret
`research-embedder` and in `service.env`.

    modal secret create research-embedder --from-dotenv <file with EMBEDDER_TOKEN=...>   # rotate: --force
    modal deploy deploy/modal/embedder_app.py

Cost at Modal's list price ($0.0000131 per core-second, $0.00000222 per GiB-second) is about $0.20 per
awake hour. At 3 epochs a day, each waking it for about 5 minutes including the idle window, that is
about 7.5 hours a month, roughly $1.50/month, plus a one-off few cents per seed ingest. The Starter plan's
$30/month credit covers it. A cold start adds about 10 to 20 seconds to the first query of an epoch.

## 5c. Citation and concept graph (`research-graph`)

The graph is built from the OpenAlex metadata the bulk ingest already stored in `state/ingest.sqlite`, so a
build makes no API or model calls. It is one immutable DuckDB file per build under `state/graph/builds/`;
`state/graph/current` names the build the API reads. Graph output is a hint for retrieval, the PI's agenda
and the validators. It is never evidence, and the citation gates are unchanged.

    research-graph build --backup          # papers, authors, institutions, cites, clusters, PageRank; Parquet copy
    research-graph concepts                # abstract concepts on the undergrad tier, behind the spot-check
    research-graph job [--no-concepts]     # what the schedule runs: concepts, rebuild if changed, backup
    research-graph gaps -n 20              # the global list of unexplored concept pairs

Concept extraction has its own caps in `config/graph-caps.toml` ($25 per run, $25/day, $50/month) and its own
ledger in `state/graph/graph-spend.sqlite`; it never draws on the epoch caps. The pilot (~56k abstracts) is
about $23 on DeepSeek V4.1 Flash.

**Spot-check instead of a hand-check.** Before stored extractions pass 10,000, the `graph_audit` model
(validator tier, Sonnet; code refuses an auditor from the extractor's family) audits 200 random abstracts
item by item: each concept must be named in the abstract, each relation's quote must be verbatim and state
that relation. Extraction continues only at 90% precision or better, and the pass is recorded once per model
and extractor version (about $1.50). Below 90%, every extraction by that model is quarantined (status
`rejected`, ignored by builds) and extraction stays stopped until the model or `EXTRACTOR_VER` changes, or
`research-graph concepts --reaudit`.

**Schedule.** `research-scheduler` triggers the graph job through the API (`POST /graph/jobs`; the API holds
the keys and the bucket credentials), so it runs wherever the scheduler and API run: at
`graph_nightly_hour` (config/autonomy.toml, 02:00 local) with incremental concepts, rebuild and backup, and
every `graph_crawl_check_minutes` a free rebuild and backup if the crawl added papers (job-store fingerprint
in each build's `build_info`). A host opts in with `RESEARCH_GRAPH_SCHEDULE=1` in the scheduler's environment;
the DigitalOcean unit sets it, the home launchd plist does not. Results go to the daily digest and
`GET /graph/jobs`. `--backup` and the job write `graph/<build_id>/<table>.parquet` and `manifest.json`
through the raw store (`RAW_STORE=s3` puts them in the private Spaces bucket). The dashboard's graph view is
at `/graph`. Claims from finished epochs go to `state/graph/claims.duckdb`, written only by the epoch runner.

## 6. GitHub

`gh` on the laptop is not logged in, so none of this was set automatically.

**Illya must do** (repository Settings)

- Actions secrets: `TURBOPUFFER_API_KEY`, `ANTHROPIC_API_KEY` (prompt gate),
  and `DEPLOY_SSH_KEY` (a key that can SSH as `research` to the agent droplet).
- Actions variables: `TURBOPUFFER_REGION`, `DEPLOY_HOST`, `DEPLOY_KNOWN_HOSTS` (`ssh-keyscan <host>`).
- An environment named `production` (deploy.yml uses it). Add a required reviewer if you want to approve each deploy.
- Branch protection on `main`: require a PR, require the `ci / test`, `ci / header-guard`,
  `ci / secrets-scan` checks, no bypass. Auto-merge stays off in phase one.

**What CI does**: ruff and the offline tests on Python 3.14; a gitleaks scan of full history; a guard
that fails any PR changing `prompts/HEADER.md`; `prompt-gate` (runs from `main`, reads a PR's prompts as
data, applies the path allowlist, runs the visible and held-out evals); deploy-on-push.

## 6b. Self-rewrite (developer agent, scheduler, auto-merge)

After every epoch a developer agent proposes a code change, a bot opens it as a `selfdev/<epoch>` PR,
CI gates it, and the scheduler merges it only if every gate is green. The updater deploys it, and the
next epoch rolls it back with a revert PR if it regresses. Processes:

- `research-developer`: spawned by the scheduler after each epoch. Holds only `RESEARCH_DEVELOPER_TOKEN`;
  refuses to start with any provider key or GitHub token. Calls the coding model (`agents.developer` in
  `config/models.toml`) through the service's `/internal/dev/complete` proxy, so the spend caps apply.
  Writes `state/selfdev/proposals/<epoch>.json`. It never runs code and never touches git.
- `research-scheduler` (launchd `com.alphainertia.research.scheduler`, env `scheduler.env`): timed epochs,
  the dev cycle, PR polling, merge, verification, rollback, the weekly eval, and the daily digest in
  `state/autonomy/digests/<day>.md`. Holds the API token, the developer token, and the bot's GitHub
  token; no provider keys. Schedule in `config/autonomy.toml` (epoch every 8 h; full eval at most weekly, at 03:00).

**What the developer may change** (`src/research/selfdev/guard.py`, enforced by the `selfdev-gate`
workflow from `main`): `src/research/agents/` except `review.py`, `lean.py`, `modeling.py`;
`src/research/tools/`, `discovery/` (not `service.py`), `retrieval/`; `prompts/*.md` (not `HEADER.md`,
with a `VERSION` bump); `dashboard/`; `notebooks/templates/`; `tests/dev/test_*.py`. Everything else is
protected core: spend caps and the model client, Lean and modeling gates, evals and fixtures, CI
workflows, the guard and the whole `selfdev` package, secrets handling, config, dependencies, deploy and
the updater. Added lines may not read the environment or files, start processes, open sockets, use
reflection, reach providers or the ledger directly, or add network clients or URLs.

**Merge rule.** A `selfdev/` PR merges only when `test`, `guard`, and `evals` all succeed (a skip is
not a success). `evals` runs only after `test` and `guard` are green and the scheduler adds the
`run-evals` label, which it does only when the month's eval budget has room. It runs main's frozen
cases and fixtures once on the PR head, and fails unless every positive control passes and no case,
refusal rate, or support recall regressed against the baseline (the latest weekly eval, posted on the
PR by the bot). Revert PRs need `test` and `guard`. One change is in flight at a time.

**Eval budget** (`config/eval-caps.toml`, confirmed): $4.00 per eval epoch, $48 a day, $50 a month. A
live eval epoch is a full lab epoch, so it must fit the PI-decision and faculty holds ($1.83 together)
while its workers spend. A full run is 12 epochs (4 epoch cases x 3 repeats), so at most $48, and always
fits a day. Full evals run only for a waiting developer PR and at most once a week on this host. The
scheduler counts each CI run at the $48 worst case and the weekly run at its actual spend, and starts
neither past $50 a month, so about one full live run fits per month. With the main caps ($150 a month)
the total ceiling is $200.

**Rollback.** If the updater has not deployed a merge within 30 minutes, or the first epoch on the new
code errors, fails a check that passed before, or drops its outcome on the same phenomenon, the
scheduler opens and merges a revert PR. A weekly-eval regression reverts the latest change.

**Human checkpoints** (dashboard, "Autonomy"): a proposal that needs protected core, a cap increase, or
a new paid resource (new dependency, model, deploy target, network client, or URL); and three
consecutive rollbacks, which stop dev cycles and merges until resolved. The dashboard also has Pause
(finish what runs, start nothing new) and a kill switch (stop the scheduler, pause the queue, cancel
the running epoch).

**Illya must do** to turn it on:

1. `deploy/home/install.sh` again (idempotent): it adds `RESEARCH_DEVELOPER_TOKEN` to `service.env`,
   creates `scheduler.env`, and installs the scheduler agent. Restart the API.
2. A fine-grained GitHub token for this repository only: Contents read/write, Pull requests read/write,
   Checks read, no Workflows, no Administration. Put it in `scheduler.env` as `RESEARCH_BOT_GITHUB_TOKEN`.
   (`gh` on this Mac is not logged in, so it cannot be used for this.) Without it, proposals are saved
   and listed in the digest but no PR is opened.
3. GitHub: an environment named `selfdev-evals` with its own low-cap provider and Turbopuffer keys (the
   PR's agent code runs there during the eval job). Branch protection on `main`: require `test`,
   `guard`, and `evals` (a skipped `evals`, as on human PRs, counts as passing there; the scheduler
   still requires a real success), and allow the bot's token to merge.
4. Eval caps are set and confirmed (above); raising them is a cap decision.
5. When the evals pass on real rows, set `automerge = true` in `config/autonomy.toml` in a reviewed PR.

## 7. Every environment variable

| Variable | Secret | Who sets it | Where | Purpose |
|---|---|---|---|---|
| `TURBOPUFFER_API_KEY` | yes | Illya | service.env, Actions | Turbopuffer client |
| `TURBOPUFFER_REGION` | no | Illya | service.env, Actions var | Turbopuffer region (default `gcp-us-central1`) |
| `TPUF_NAMESPACE_PREFIX` | no | optional | service.env | Prefix for every namespace (staging) |
| `ANTHROPIC_API_KEY` | yes | Illya | service.env, Actions | Claude |
| `MODAL_PROXY_TOKEN_ID` | yes | Illya | service.env | Modal Proxy Token id: Model APIs and the Leanstral batch |
| `MODAL_PROXY_TOKEN_SECRET` | yes | Illya | service.env | Modal Proxy Token secret |
| `MODAL_MODEL_API_URLS` | no | Illya | service.env | `model=url` pairs, one Model API service URL per model |
| `MODAL_TOKEN_ID` | yes | optional (Illya) | laptop only | Account token from `modal token new`, for deploys; not used by the service |
| `MODAL_TOKEN_SECRET` | yes | optional (Illya) | laptop only | Account token secret, for deploys |
| `LEANSTRAL_URL` | yes | optional (Illya) | service.env | The deployed Leanstral prove endpoint |
| `RESEARCH_API_TOKEN` | yes | install.sh generates (home); Illya (droplet) | service.env | Dashboard and HTTP API bearer token |
| `RESEARCH_REVIEWER_TOKEN` | yes | install.sh generates | service.env and reviewer.env | Reviewer-only model proxy token |
| `RESEARCH_SERVICE_URL` | no | install.sh | reviewer.env, scheduler.env | Where the reviewer, developer, and scheduler reach the service |
| `RESEARCH_DEVELOPER_TOKEN` | yes | install.sh generates | service.env and scheduler.env | Developer-only model proxy token |
| `RESEARCH_BOT_GITHUB_TOKEN` | yes | Illya | scheduler.env | Fine-grained token for self-dev PRs, merges, and reverts |
| `RESEARCH_BIND_HOST` | no | install.sh | service.env | `127.0.0.1` (or the tailnet IP) |
| `RESEARCH_PORT` | no | install.sh | service.env | Default `8710` |
| `RESEARCH_STATE_DIR` | no | install.sh | service.env | Records, traces, scratch, spend ledger |
| `RESEARCH_REPO_DIR` | no | install.sh | service.env | Checkout, for the git revision |
| `RESEARCH_GITHUB_REPO` | no | optional | service.env | Dashboard's "Open PRs" link |
| `EMBEDDER_URL` | no | set (Modal endpoint) | service.env | Where queries and documents are embedded; empty means BM25-only search and no ingest |
| `EMBEDDER_TOKEN` | yes | generated; also in Modal Secret `research-embedder` | service.env | Bearer token for the Modal embedder |
| `SANDBOX_TRANSPORT` | no | install.sh / Illya | service.env | `local`, `ssh`, or empty (no product path ships) |
| `SANDBOX_ROOT` | no | install.sh | service.env | Local inbox/outbox directory |
| `SANDBOX_SSH_HOST` | no | Illya | service.env (droplet) | `sandbox@<private IP>` |
| `SANDBOX_SSH_KEY` | path | Illya | service.env (droplet) | Private key path for the sandbox SSH user |
| `SANDBOX_REMOTE_ROOT` | no | Illya | service.env (droplet) | `/srv/sandbox/jobs` |
| `SANDBOX_PYTHON` | no | install.sh / cloud-init | worker unit | The sandbox's 3.12 kernel venv |
| `SANDBOX_LEAN_PROJECT` | no | install.sh / cloud-init | worker unit | Prebuilt Mathlib project |
| `SANDBOX_ELAN_HOME` | no | install.sh / cloud-init | worker unit | Lean toolchains |
| `SANDBOX_EXTRA_RO` | no | optional | worker unit | Extra read-only paths for the jail (colon-separated) |
| `SANDBOX_MEM_MB` | no | install.sh / cloud-init | worker unit | Per-job memory limit (Linux) |
| `SANDBOX_COMPARATOR_CMD` | no | optional (Illya) | worker unit | Statement-fidelity check: argv template, exit 0 = the solution's theorem matches `Challenge.lean` |
| `SANDBOX_KERNEL2_CMD` | no | optional (Illya) | worker unit | Second-kernel replay (e.g. nanoda over a lean4export dump): argv template, exit 0 = accepted |
| `RESEARCH_APP_DIR` | no | units | updater | Checkout that `update.sh` updates |
| `RESEARCH_DEPLOY_BRANCH` | no | optional | updater | Default `main` |
| `RESEARCH_LOG_DIR` | no | optional | updater | Default `state/logs` |
| `RESEARCH_BASE`, `RESEARCH_CONF_DIR`, `RESEARCH_REPO_URL` | no | optional | install.sh | Install locations |
| `DO_REGION`, `DO_IMAGE`, `DO_AGENT_SIZE`, `DO_SANDBOX_SIZE` | no | Illya | provision.sh | Droplet choices |
| `DO_SSH_KEY_FINGERPRINT` | no | Illya | provision.sh | Login key for new droplets |
| `SPACES_BUCKET` | no | Illya | provision.sh | Bucket name (default `alpha-inertia-research`) |

## 8. Day-one checklist

1. Rotate the Turbopuffer key (section 1).
2. Wake the home server, `tailscale up`, enable Remote Login, authorize the laptop key (section 3).
3. Run `deploy/home/install.sh --with-lean` on it; fill `service.env`.
4. Confirm `config/prices.toml` and `config/caps.toml` in a PR.
5. Fill the positive-control fixtures in `evals/fixtures/` with published numbers and citations
   (until then those cases are skips, and a skip never adopts a prompt).
6. Open the dashboard through the tunnel, warm the namespaces, and run a search.
7. Ingest a pilot corpus (separate worker), then start the first epoch from the dashboard preset.
