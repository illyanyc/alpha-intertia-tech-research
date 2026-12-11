"""Embedding client for the nomic text/vision embedder (``EMBEDDER_URL``).

The 3.14 service never imports torch or ONNX. It posts text to the embedder over HTTP and gets
back 768-d vectors: either the Modal web endpoint in ``deploy/modal/embedder_app.py`` (bearer
token ``EMBEDDER_TOKEN``) or the runbook's local Python 3.12 helper in ``embedder/server.py``.
"""

from __future__ import annotations

import asyncio
from typing import Protocol

import httpx

from research.config import Settings
from research.models import VECTOR_DIM

DOCUMENT_BATCH = 16  # well under the embedder's 64-text limit, so one request stays short
DOCUMENT_TIMEOUT_S = 300.0
QUERY_TIMEOUT_S = 60.0  # covers a Modal cold start (container boot + model load)
# Modal preempts containers; the request in flight then fails with a 5xx or a dropped connection, and a retry
# lands on a fresh container. Document embeds come from long crawl jobs, so they retry.
DOCUMENT_ATTEMPTS = 4
RETRY_BASE_S = 2.0


class Embedder(Protocol):
    async def embed_query(self, text: str) -> list[float]: ...


class DocumentEmbedder(Protocol):
    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class EmbedderError(RuntimeError):
    pass


class HttpEmbedder:
    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout: float = QUERY_TIMEOUT_S,
        client: httpx.AsyncClient | None = None,
        batch_size: int = DOCUMENT_BATCH,
    ):
        self.batch_size = batch_size
        self._url = base_url.rstrip("/") + "/embed"
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        # Modal answers a request that runs past 150 s with a 303 to a same-host result URL; follow it.
        self._client = client or httpx.AsyncClient(timeout=timeout, headers=headers, follow_redirects=True)
        if client is not None and token:
            self._client.headers.update(headers)

    async def _embed(self, texts: list[str], kind: str, request_timeout_s: float | None = None,
                     attempts: int = 1) -> list[list[float]]:
        kw = {"timeout": request_timeout_s} if request_timeout_s else {}
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                resp = await self._client.post(self._url, json={"texts": texts, "kind": kind}, **kw)
            except httpx.TransportError as exc:
                if last:
                    raise EmbedderError(f"embedder unreachable: {type(exc).__name__}") from exc
                await asyncio.sleep(RETRY_BASE_S * 2 ** attempt)
                continue
            if (resp.status_code >= 500 or resp.status_code == 429) and not last:
                await asyncio.sleep(RETRY_BASE_S * 2 ** attempt)
                continue
            if resp.status_code != 200:
                raise EmbedderError(f"embedder returned HTTP {resp.status_code}")
            vectors = resp.json().get("vectors") or []
            if len(vectors) != len(texts) or any(len(v) != VECTOR_DIM for v in vectors):
                raise EmbedderError("embedder returned an unexpected shape")
            return [[float(x) for x in v] for v in vectors]
        raise EmbedderError("embedder retries exhausted")

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "query"))[0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """``search_document:`` vectors, in batches the embedder accepts."""
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(await self._embed(texts[i:i + self.batch_size], "document", DOCUMENT_TIMEOUT_S,
                                         attempts=DOCUMENT_ATTEMPTS))
        return out

    async def aclose(self) -> None:
        await self._client.aclose()


def embedder_from_settings(settings: Settings) -> HttpEmbedder | None:
    """The one place the embedder is built, so every caller sends ``EMBEDDER_TOKEN``."""
    if not settings.embedder_url:
        return None
    token = settings.embedder_token.get_secret_value() if settings.embedder_token else None
    return HttpEmbedder(settings.embedder_url, token=token)
