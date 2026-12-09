"""Citation and concept graph: DuckDB edge tables built from the OpenAlex metadata the bulk ingest pulls.

Graph output is a hint for retrieval, agenda setting, and novelty checks. It is never evidence: every claim
still needs a quoted chunk from the store that passes the quote-match gate.
"""

from research.graph.service import GraphService, open_graph_service

__all__ = ["GraphService", "open_graph_service"]
