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
src/research/models_client.py  one model client (Anthropic for now); spend reserved before every call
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
src/research/discovery/    literature discovery from free sources into the store (agent tool, CLI, POST /discovery)
src/research/queue.py      asyncio.Queue, one epoch at a time; pause, resume, cancel; live events for the dashboard
dashboard/index.html       local dashboard, served by the API at / (reach it through an SSH tunnel or the tailnet)
src/research/chat/         agent conversations: group chat rooms, recorded epoch handoffs, SQLite/Postgres + JSONL storage
dashboard/chat.html        conversations dashboard at /chat: rooms, threads, agent graph, message flow, JSON import/export
deploy/home/                install.sh + launchd agents (macOS) or systemd user units: run on the home machine
deploy/digitalocean/       cloud-init for the agent and sandbox droplets, hardened systemd units, provision.sh (dry run)
deploy/modal/              optional Modal backend: network-blocked notebook sandbox, bulk embedding
deploy/update.sh           auto-update from GitHub: fast-forward, sync, offline tests, restart or roll back
evals/                     cases.json (visible), heldout.json (CI only), fixtures/ (published numbers, filled by Illya)
prompts/                   HEADER.md (fixed rules) + one template per agent + VERSION
config/                    prices.toml, caps.toml (both must be confirmed by Illya), models.toml, discovery.toml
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

## Discovery

Agents, the CLI, and `POST /discovery` find new papers on free sources and add the ones that pass a
corpus's admission rule, so every agent can search them.

```bash
uv run research-discover run --corpus negative-energy "quantum inequalities" --dry-run
uv run research-discover run --corpus energy-grid "forced oscillation inverter" --max 10
uv run research-discover recent
```

Pipeline: search arXiv, OpenAlex, Semantic Scholar, and CORE in parallel, each behind its own
minimum request interval (`config/discovery.toml [rate]`; arXiv's is its published 3 s). Merge
records of the same work by arXiv id, DOI, or folded title. Skip anything already in the
namespace under that key, DOI (any case), arXiv id, or content hash. Admit by the corpus's term
rule (`[admission.*]`). Full text is fetched (Unpaywall fills in an open PDF by DOI) and chunked
300/50 words with a page per row only under the licenses in `[license]`; everything else is one
abstract row. Rows are embedded with the helper's `search_document:` prefix and upserted through
`Store.upsert`, each with `source`, `url`, `license`, `fetched_at`, `requested_by`, and the run id.

Limits: discovery spends no model dollars, but it refuses to run when the caps are unconfirmed or
the day, month, or (for an agent) epoch cap is already spent. It also has its own per-epoch and
per-day call limits and a daily new-document limit, because Turbopuffer writes are not priced in
`prices.toml`. OpenAlex is dropped for the day before its free allowance runs out. A 429 is
reported for that source and never retried in a loop. Keys are optional and env-only:
`DISCOVERY_CONTACT_EMAIL` (needed for Unpaywall and the polite pools), `OPENALEX_API_KEY`,
`S2_API_KEY`, `CORE_API_KEY`. The dashboard's "Discovered literature" panel lists what was added.

YouTube is not a source. The official API downloads captions only for videos the account owns,
and the YouTube API Developer Policies limit how long API data may be stored, which a permanent
corpus cannot honour. Third-party downloaders would break the terms. The video shelf stays empty
until that changes.

Agents use it as the `discover_literature` tool (`research.discovery.tool.tool_spec()` /
`run_tool`, or `AgentDeps.discover` in-process). The agent prompts do not call it yet.

## Agent conversations

Rooms (`POST /chat/rooms`) put two to eight agents in one discussion: the built-in roles, or ad-hoc
personas routed to any model in `config/models.toml`. Turn-taking is `round_robin`, `addressed`
(whoever the last message named), or `moderator` (a moderator call picks the next speaker or stops).
A room stops at `max_turns`, at its budget, when a full round passes or says done, when the
moderator stops it, on a spend cap, or from the dashboard. Every call is reserved on the shared
ledger under `room-{id}`, so the epoch cap applies per room, the day and month caps apply across
rooms and epochs, and the room budget is clamped to the epoch cap. Agents may cite only the
evidence ids the room was given (`epoch_id` loads that epoch's pack); an invented id is repaired.

Every epoch handoff (research → solver → formalizer → lean → modeling → engineering → review, and
the engineering research callback) is recorded as a 1:1 conversation with the stage JSON, tokens,
cost, and evidence ids. The modeling handoff omits predictions, as the modeling agent never sees them.

Each message has an id, a parent id (threads branch when a reply targets an older message), the
room, sender, recipients, timestamps, tokens, cost, and evidence ids. Messages are written to the
database (`CHAT_DB_URL`: unset for SQLite at `state/chat.sqlite`, or `postgresql://...`) and to
`state/conversations/{id}.jsonl` (versioned, `schema_version: 1`). `GET /chat/export` and
`POST /chat/import` move conversations as one versioned JSON document; import is idempotent.
With `CHAT_MEMORY_INDEX=1`, closed conversations are summarized (no model call) into `agent-memory`
as `conversation_summary` rows, searchable at `GET /chat/memory/search` and never read as lessons.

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
