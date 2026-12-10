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
src/research/models_client.py  one model client (Anthropic SDK + Modal Model APIs over httpx); agent -> tier -> model
src/research/spend.py      reservation ledger (SQLite): input + expected output reserved, max_tokens clamped to the caps
src/research/lab/          the research lab: PI, referees, faculty verdict, escalation, Leanstral batch
src/research/scratch.py    per-epoch SQLite scratch, exported into the record then wiped
src/research/memory.py     agent-memory namespace: one Lesson per epoch, read as hints
src/research/agents/       research, solver, formalizer + Lean prover, modeling, engineering
src/research/epoch.py      the handoff order and the one failure rule
src/research/sandbox.py    job files (inbox/outbox); local-dir or SSH transport; the service never runs a kernel
src/research/sandbox_worker.py  runs jobs in bubblewrap (Linux) or sandbox-exec (macOS): empty env, no network
src/research/gates.py      Lean gate (locked statement, no sorry/axiom, no proof-side metaprograms, #print axioms
                           allowlist, runner-written Challenge.lean, comparator + second kernel) and the blinded
                           modeling gate (literal scan, rtol 1e-2 / atol 1e-9, perturbed rerun, null model)
src/research/verification.py  config/verification.toml; null-model inputs (seeded random inputs) and verdict
src/research/ledger.py     claim ledger: every claim with evidence ids, checks run, status, verifier (runner only)
sandbox/lean/              Lean project pinned to Mathlib v4.36.0 (prebuilt in the sandbox image)
sandbox/requirements.txt   the sandbox's Python 3.12 kernel venv (NumPy, SciPy, QuTiP, Qiskit Aer, OMPython)
src/research/checks.py     runner-computed checks: Pack (quotes vs stored text), Refusal, Lean, Model, Product, Spend,
                           Ledger (an unrefused product path rests on no failed claim),
                           Citations
src/research/citations/    citation agent: deterministic citation checks, support judge, reports, bibliographies
src/research/agents/review.py   reviewer: proposal only; cannot mark a failed check passed or edit HEADER.md
src/research/review_worker.py   reviewer process: refuses to run with provider keys or git tokens in its env
src/research/evals.py      frozen cases x3 (majority), skips are never passes, adoption gate vs previous version
src/research/promptgate.py path allowlist for bot prompt PRs (prompts/*.md, prompts/VERSION, reviews/*.json)
src/research/discovery/    literature discovery from free sources into the store (agent tool, CLI, POST /discovery)
src/research/queue.py      asyncio.Queue, one epoch at a time; pause, resume, cancel; live events for the dashboard
dashboard/index.html       local dashboard, served by the API at / (reach it through an SSH tunnel or the tailnet)
src/research/chat/         agent conversations: group chat rooms, recorded epoch handoffs, SQLite/Postgres + JSONL storage
src/research/audit/        append-only audit log of every conversation (hash chain, signed checkpoints), Slack mirror, export
deploy/audit/              audit writer, mirror and export units, root installer (from GitHub main), Slack setup, archive pull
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
| `energy-grid` | `energy-grid` (primary topic: grid stability) |
| `world-models` | `world-models` (second topic: self-supervised world models with memory) |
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

One-click sign-in on the server: `uv run research-dashboard` (or `research-dashboard epochs|chat`) reads
the token from the environment or `~/.config/research/service.env`, gets a one-time login code from the
API, and opens `/library#login=<code>`. The code lives in the URL fragment (never sent to a server or
logged), is single-use and expires in 60 s; the page trades it for a session token that expires after
12 hours or when the API restarts. The long-lived token never goes into a URL.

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

## The research lab

`config/models.toml` maps each agent to a tier and each tier to a model; change a model there, not in
code. No Gemini or OpenAI anywhere: Claude (including Fable) on the Claude API, and open models on
Modal's per-token Model APIs (a Modal Proxy Token in `MODAL_PROXY_TOKEN_ID` / `MODAL_PROXY_TOKEN_SECRET`,
and one service URL per model in `MODAL_MODEL_API_URLS`).

| Tier | Model | Does |
|---|---|---|
| PI | Claude Fable 5.2 (fallback Opus 5.5) | agenda; continue / kill / ship-candidate |
| Researcher | Claude Opus 5.5 | mechanism card; one revision |
| Postdoc, formal | Claude Sonnet 5.5 | formalizer, Lean first pass |
| Postdoc, code | Kimi K3.1 Pro on Modal (fallback Sonnet) | blinded notebook, product path |
| Undergrads | DeepSeek V4.1 Flash on Modal (fallback Haiku) | search, digests, room moderation |
| Validator A / B | Kimi on the card / Sonnet on the notebook and path | referee reports |
| Faculty | Sonnet chair + GLM 5.3 reader + runner checks | `FacultyVerdict` |

Independence: an artifact counts only if the runner checks pass, nobody vetoes it, and a reviewer
from a family that did not author it approves; the author's own family may veto but never approves
alone. The GLM reader's approval is required on every epoch; a chair/reader split on a ship candidate
goes to Illya. Escalation: one per epoch to the PI's model, only with $0.50 left after the
pre-reserved audit (PI decision and faculty, held before any worker runs): a card rejected after its
revision when the PI marked the line worth continuing, or a critical Lean claim. A notebook crash
retries once, then runs on Sonnet; `matched=false` is never escalated; a quote-match failure reruns
the search on Haiku. The reviewer process writes `reviews/{epoch_id}.faculty.json` beside the
proposal. `POST /chat/rooms/faculty/{epoch_id}` records a faculty discussion as a room (it decides
nothing), and `POST /chat/rooms/lab-meeting` puts the PI, researcher, and both validators in one.

Spend: each call reserves input at the input rate plus the agent's expected output at the output
rate (seeded in `models.toml`, replaced by the measured median after ten epochs), and its
`max_tokens` is clamped under the same lock so the worst case fits every cap after settled spend and
every other call in flight.

Leanstral 1.5 (self-hosted on a Modal H200) is an optional nightly batch for Lean statements the
Sonnet pass could not prove: off (`[lean_batch] enabled = false`) until Illya deploys
`deploy/modal/leanstral_app.py`. `research-lean-batch` holds `max_minutes` of GPU against the caps,
and a returned proof counts only after it compiles in the sandbox.

## Agent conversations

Rooms (`POST /chat/rooms`) put two to eight agents in one discussion: the built-in roles, or ad-hoc
personas routed to any model in `config/models.toml`. Turn-taking is `round_robin`, `addressed`
(whoever the last message named), or `moderator` (a moderator call picks the next speaker or stops).
A room stops at `max_turns`, at its budget, when a full round passes or says done, when the
moderator stops it, on a spend cap, or from the dashboard. Every call is reserved on the shared
ledger under `room-{id}`, so the epoch cap applies per room, the day and month caps apply across
rooms and epochs, and the room budget is clamped to the epoch cap and enforced as this key's cap. Agents may cite only the
evidence ids the room was given (`epoch_id` loads that epoch's pack); an invented id is repaired.

Agents open rooms on their own with the typed `open_room` action (`topic`, `participants`, `reason`,
`max_turns`, optional `budget_usd`; `research.chat.broker`, limits in `config/rooms.toml`):

- **The PI** opens the epoch's initial rooms in its agenda call (at least `pi_initial_min = 1`, at most
  `pi_per_epoch = 2`, when one fits the budget). Before its decision it waits up to
  `close_wait_seconds = 300` for the epoch's rooms, stops the rest, and reads their outcomes, which go
  into the decision prompt as advisory (never evidence) and onto the epoch record (`rooms`,
  `rooms_refused`). Rooms run beside the stages and never feed a stage's prompt.
- **Any epoch agent** (the researcher tier included) sees an optional `open_rooms` field in its reply
  schema while it has rooms left (`per_agent_per_epoch = 1`).
- **Any room participant** may add `open_room` to a turn; a room opened from a room is depth 1 and
  cannot open another (`max_depth = 1`, `children_per_room = 1`).
- **Any agent from outside**: `POST /chat/rooms/open` with `opener` and the action fields.

Guardrails: at most `max_concurrent = 3` rooms running (dashboard rooms count but are never refused)
and `max_per_epoch = 4` agent-opened rooms per epoch (per UTC day outside epochs). A room's budget is
`default_budget_usd = 0.30` (at most `max_budget_usd = 0.50`), clamped to the epoch cap and to what is
left of the epoch's `epoch_pool_usd = 0.80`; one round of the participants' expected turn cost must
fit it; and it must leave `day_headroom_usd = 2.50` of the day cap for the next epoch and fit the
month cap. Spend still goes through the room's own ledger key, so the epoch, day, and month caps apply
unchanged. Each agent-opened room starts with a system message from its opener giving the reason (the
graph shows it as opener → participants), and the conversation's `origin` records opener, source,
reason, parent room, and depth; refusals are logged and kept on the epoch record.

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

## Audit log and Slack mirror

Every conversation header and message also goes to an append-only audit log on the agent droplet, which
agents cannot change:

- **Writer.** `research-audit.service` runs as the `research-audit` user, with no network, from a root-owned
  install built from GitHub main (`/opt/research-audit`, kept current by `research-audit-update.timer`). It owns
  `/var/lib/research-audit` (mode 700). The research user reaches it only through `/run/research-audit.sock`,
  whose protocol has `append`, `status`, `verify` and `checkpoint` and nothing else. SQLite triggers refuse
  UPDATE and DELETE. A JSONL copy carries `chattr +a`. Each event stores the caller's uid.
- **Integrity.** Each event hashes its predecessor's hash. Every 50 events, every hour and before each export,
  the writer signs the head with an Ed25519 key. A message id re-sent with different content is appended as a
  `message_conflict` (the original stays). `research-audit verify` recomputes the chain, the signatures and the
  JSONL copy and flags any gap or mismatch. The dashboard's sidebar badge shows the result (click it to recompute),
  and so does `/audit` in Slack.
- **Slack.** `research-audit-mirror.service` posts each event, in log order, to private channels: one per room
  (`room-<date>-<title>-<id>`; the topic holds the opener, the participants and the reason) and one per epoch for
  the PI, researcher, validator and committee handoffs. Each post carries the agent's name and role. When a room
  closes its channel is archived (never deleted). The client cannot call `chat.update` or `chat.delete`; a test
  enforces this. While Slack is down the cursor does not move, so the mirror retries in order and loses nothing.
  To set up the tokens, run `ssh -t root@<droplet> research-audit-slack-setup` once.
- **Export.** Each night `research-audit-export.timer` writes signed bundles to `AUDIT_EXPORT_TARGETS` in
  `/etc/research-audit/audit.env` (`file://` now; `s3://bucket/prefix` with `AUDIT_S3_*` and Object Lock for
  Spaces). Existing files are never overwritten. `deploy/audit/archive-pull.sh` pulls them over a read-only rrsync
  account and checks them with `research-audit verify --export DIR --key-file DIR/CHECKPOINT_KEY.pub`.
- **Backfill.** `research-audit-backfill` re-sends every stored conversation, and the API does the same at
  start. The writer skips anything it already has.

## Citations

The citation agent (`src/research/citations/`, `config/citations.toml`) runs after every stage
handoff, on every chat-room batch (`room_batch_messages`, and the rest when a room closes), on the
finished epoch's artifacts, and as a sweep over past epochs and rooms (every `sweep_interval_s` in
the API process, or `research-citations sweep`). Deterministic checks come first:

- every claim-bearing statement cites evidence (card statement, steps, constraints, and inputs;
  `already_exists` in a product path; claim-bearing room messages). A card statement cites the ids
  written in it (`[key#n]`), or else inherits the card's `supported_by`;
- every cited id has a row in Turbopuffer and its source is in the raw-file manifest
  (`state/citations.sqlite`, written by `Store.upsert`; sources written before it existed are
  backfilled once from the namespaces, `research-citations backfill-manifest`);
- the row's DOI (Crossref) or arXiv id (arXiv API) resolves, from cached metadata, behind per-host
  intervals and a per-run lookup limit. An unchecked id is a warning and the sweep retries it;
- quoted text matches the stored chunk (pack quotes and quotes written inside a claim);
- nothing cites a source the author was never given (outside the pack or the room's evidence, or a
  DOI in the text that no given hit carries).

Then the undergrad tier (`citation_check` in `config/models.toml`) labels each claim against its
cited passages as supports, partial, contradicts, or irrelevant, in batches. A label that disagrees
with the author goes to the validator whose family did not write the artifact (Kimi for
Anthropic-written work, Sonnet for Kimi-written work); its label is final. Labels are cached by claim
and passages. Contradicts, irrelevant, and a claim the judge could not reach (budget) block; partial
warns. Inside an epoch the calls are charged to the epoch; rooms (`room_usd`) and the sweep
(`sweep_usd_per_day`) have their own ledger keys, and every key counts against the day and month caps.

Each check writes a JSON report to `state/citations.sqlite`; the epoch's report is also stored in its
record and at `state/records/{epoch}.citations.json`, with `{epoch}.bib` (BibTeX) and
`{epoch}.csl.json`. A report with a blocking issue fails the `Citations` gate: a matched epoch becomes
blocked and the faculty verdict cannot count it, like a failed Lean or model check. The faculty reader
also receives the report. API: `GET /citations/flagged`, `GET /citations/reports[/{id}]`,
`GET /epochs/{id}/citations`, `GET /epochs/{id}/bibliography?format=bibtex|csl`,
`POST /citations/sweep`. The dashboard's "Flagged citations" panel lists flagged claims.
`prompts/citation.md`, `config/citations.toml`, and `src/research/citations/` are protected core: the
reviewer, the prompt gate, and self-rewrite PRs cannot change them.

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

## Reference data packs

`sandbox/data/<corpus>/` holds benchmark data an epoch can compute with (`src/research/refdata.py`). The
`energy-grid` pack ships the `gridbench` package (NumPy only): IEEE 9/14/39-bus and Kundur two-area cases
with machine data (MATPOWER case files, OpenIPSL BSD-3-Clause, Athay/Pai), an AC power flow and linearized
classical-machine model (`classical_model`, `modes`, `peak_gain`, `state_space` for an LMI), the Ko and Zhu
training-load profile and harmonics, mode bands, and the declared amplitude limit L (0.036 Hz peak bus
frequency deviation, with published alternates). Every notebook job on that corpus carries the package as job
files, so it works in the no-egress jail on every transport. `CATALOG.md` goes into the PI, research, solver,
engineering and validator prompts (as not-evidence, dropped first when a prompt is over budget) and into the
blinded modeling task. Data cards (`cards/*.md`) and the public documents in `gridbench/data/sources.toml`
(each with its license) are corpus sources: `research-seed-ingest --pack energy-grid [--only k1,k2] [--dry-run]`
writes them and records each in the citations manifest. `scripts/build_gridbench.py` regenerates the case
JSON from the pinned upstream commits.

## Bulk ingest and the Library

`research-bulk start --name pilot --corpus energy-grid --cap 50 --hops 1` queues a job; `research-bulk worker`
runs it: an OpenAlex core set, citation expansion by hop with pruning, full text from legitimate sources only
(open-access locations, arXiv, PMC, CORE, repositories, OSTI and regulator sites; never shadow libraries;
robots.txt honoured), raw PDFs content-addressed in the private bucket (`RAW_STORE=s3`), chunks embedded on the
Modal GPU endpoint (`EMBEDDER_BULK_URL`), rows written to Turbopuffer, and every batch snapshotted as Parquet
under `vectors/<namespace>/<job>/`. Paywalled papers get an abstract row and a place in the wanted queue.
Spend is charged against `config/ingest.toml`, separate from epoch caps. Jobs are resumable.

Read API for the dashboard Library page: `GET /library/documents`, `GET /library/documents/{doc_id}`,
`GET /library/documents/{doc_id}/raw`, `GET /ingest/jobs[/{id}]`, `POST /ingest/jobs/{id}/pause|resume`,
`GET /ingest/wanted`. Plan: `plans/corpus-expansion.plan.md` in the project store.
