# Discovery fixtures

Recorded on 2026-12-09 from the live free APIs, trimmed for size. Tests replay them through
`httpx.MockTransport`; no test opens a socket.

| File | Request |
|---|---|
| `arxiv_quantum_inequalities.xml` | `export.arxiv.org/api/query?search_query=all:"quantum inequalities"&max_results=3` (verbatim) |
| `openalex_quantum_inequalities.json` | `api.openalex.org/works?search=quantum inequalities negative energy&per-page=3&select=...` (verbatim) |
| `core_quantum_inequalities.json` | `api.core.ac.uk/v3/search/works/?q=quantum inequalities&limit=2`, anonymous; reference and provider lists removed |
| `unpaywall_physletb_2003_07_026.json` | `api.unpaywall.org/v2/10.1016/j.physletb.2003.07.026`; `oa_locations` cut to one, `z_authors` removed |
| `s2_429.json` | `api.semanticscholar.org/graph/v1/paper/search` without a key: the live answer was HTTP 429 on every try |
| `s2_synthetic_search.json` | **Synthetic.** Shaped from the documented `paper/search` response because the live API only returned 429. Ids, DOIs and titles are placeholders, not real papers |

The PDF used by the full-text tests is generated in `tests/test_discovery.py`, not recorded.
