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
```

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
