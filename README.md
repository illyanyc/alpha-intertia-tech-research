# alpha-intertia-tech-research

Research-agent system: a Python 3.14 service that searches Turbopuffer corpora
(`negative-energy`, `quantum-compute`), runs typed agent epochs
(research → solver → formalizer/Lean → modeling → engineering → reviewer),
and gates every claim through a sandboxed Lean check and a blinded notebook model.

## Layout

```
src/research/api.py        FastAPI control API (bearer token, bound to localhost/tailnet)
src/research/store.py      AsyncTurbopuffer: corpus -> namespace, idempotent upsert, hybrid search
src/research/models.py     Pydantic types shared by the API, the store, and the agents
src/research/embedder.py   client for the Python 3.12 query-embedding helper
embedder/                  the 3.12 helper itself (nomic-embed-text-v1.5, fp32 ONNX)
src/research/prompting.py  assemble(): header + template + corpus, phenomenon, budget, scratch, hits, lessons, failures
src/research/models_client.py  Claude / Gemini / OpenAI behind one client; spend reserved before every call
src/research/spend.py      reservation ledger (SQLite) against epoch, day, month caps and epochs/day
src/research/scratch.py    per-epoch SQLite scratch, exported into the record then wiped
src/research/memory.py     agent-memory namespace: one Lesson per epoch, read as hints
src/research/agents/       research, solver, formalizer + Lean prover, modeling, engineering
src/research/epoch.py      the handoff order and the one failure rule
src/research/sandbox.py    job files (inbox/outbox); local-dir or SSH transport; the service never runs a kernel
src/research/sandbox_worker.py  runs jobs in bubblewrap (Linux) or sandbox-exec (macOS): empty env, no network
src/research/gates.py      Lean gate (locked statement, no sorry/axiom, #print axioms allowlist) and the
                           blinded modeling gate (literal scan, rtol 1e-2 / atol 1e-9, perturbed rerun)
sandbox/lean/              Lean project pinned to Mathlib v4.36.0 (prebuilt in the sandbox image)
sandbox/requirements.txt   the sandbox's Python 3.12 kernel venv (NumPy, SciPy, QuTiP, Qiskit Aer, OMPython)
src/research/checks.py     runner-computed checks: Pack (quotes vs stored text), Refusal, Lean, Model, Product, Spend
src/research/agents/review.py   reviewer: proposal only; cannot mark a failed check passed or edit HEADER.md
src/research/review_worker.py   reviewer process: refuses to run with provider keys or git tokens in its env
src/research/evals.py      frozen cases x3 (majority), skips are never passes, adoption gate vs previous version
src/research/promptgate.py path allowlist for bot prompt PRs (prompts/*.md, prompts/VERSION, reviews/*.json)
src/research/queue.py      asyncio.Queue, one epoch at a time; pause, resume, cancel; live events for the dashboard
dashboard/index.html       local dashboard, served by the API at / (reach it through an SSH tunnel or the tailnet)
deploy/home/                install.sh + launchd agents (macOS) or systemd user units: run on the home machine
deploy/digitalocean/       cloud-init for the agent and sandbox droplets, hardened systemd units, provision.sh (dry run)
deploy/modal/              optional Modal backend: network-blocked notebook sandbox, bulk embedding
deploy/update.sh           auto-update from GitHub: fast-forward, sync, offline tests, restart or roll back
evals/                     cases.json (visible), heldout.json (CI only), fixtures/ (published numbers, filled by Illya)
prompts/                   HEADER.md (fixed rules) + one template per agent + VERSION
config/                    prices.toml, caps.toml (both must be confirmed by Illya), models.toml
```

Epochs refuse to start until `confirmed = true` is set in both `config/prices.toml` and
`config/caps.toml`.

## Run locally

```bash
uv sync
uv run pytest            # offline: every test uses in-memory fakes
export TURBOPUFFER_API_KEY=...  RESEARCH_API_TOKEN=...
uv run research-api      # serves on 127.0.0.1:8710
```

| Corpus id | Turbopuffer namespace |
|---|---|
| `negative-energy` | `negative-energy` |
| `quantum` | `quantum-compute` |
| (agent notes) | `agent-memory` |

`POST /items` stores rows the ingest worker already embedded (ids like `{paper key}#{n}`;
re-adding a source replaces its rows and deletes ids the new extract no longer has).
`POST /search` runs BM25 on `text`+`title` and ANN on the query vector in one `multi_query`,
fuses with reciprocal rank fusion, and with `visual: true` rescores figures and frames as
text cosine on the same page or timestamp plus 4 × image cosine.
Ids in `GET /items/{id}` must be percent-encoded (`#` → `%23`).

## Dashboard

Open `http://127.0.0.1:8710/` through an SSH tunnel (`ssh -L 8710:127.0.0.1:8710 <host>`) or the
tailnet, and paste `RESEARCH_API_TOKEN`. It shows spend against the caps, the queue, live agent
calls with the reasoning each provider returned (labeled summarized or raw), every epoch's checks,
evidence pack, mechanism card (each English math claim beside its locked Lean statement), model
run, Lean log, product path, and full agent trace. Controls: queue an epoch on either corpus, pause,
resume, cancel, lower caps (never raise), search. Same-origin only; no CORS is enabled.

## Self-rewrite and the autonomous loop

`research-scheduler` runs research epochs on a timer, then a dev cycle after each one: the keyless
`research-developer` proposes a change to allowlisted modules (agents, tools, prompts, discovery,
retrieval, dashboard, notebook templates), a bot opens it as a `selfdev/` PR, and the PR merges only
if CI, the frozen evals with positive controls, and a regression comparison against the base all pass
(`.github/workflows/selfdev-gate.yml`). The updater deploys it; the next epoch reverts it if it
regresses. Protected core (caps, model client, gates, evals, CI, the guard, secrets, deploy) is off
limits. Auto-merge is off until Illya sets `automerge = true` in `config/autonomy.toml` and adds the
bot token. Daily digest: `state/autonomy/digests/`. Setup: docs/setup-guide.md, section 6b.

## Epoch configs

`epochs/*.toml` name a corpus and a phenomenon plus the plan around them (sources to ingest,
modeling plan, Lean target, product spec, kill criteria). The dashboard lists them as presets.
The first one is `epochs/grid-stability-001.toml`: stability certificates for flexible AI
data-center loads, on the `energy-grid` corpus (namespace `energy-grid`).
