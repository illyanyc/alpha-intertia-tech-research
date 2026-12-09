"""Query embedding client.

The 3.14 service never imports torch or ONNX. It sends one query string to the runbook's
Python 3.12 helper (``embedder/server.py``) over localhost and gets back a 768-d vector.
"""

from __future__ import annotations

from typing import Protocol

import httpx

from research.models import VECTOR_DIM


class Embedder(Protocol):
    async def embed_query(self, text: str) -> list[float]: ...


class DocumentEmbedder(Protocol):
    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class EmbedderError(RuntimeError):
    pass


DOCUMENT_BATCH = 64  # the helper's request limit
DOCUMENT_TIMEOUT_S = 300.0


class HttpEmbedder:
    def __init__(self, base_url: str, *, timeout: float = 10.0, client: httpx.AsyncClient | None = None):
        self._url = base_url.rstrip("/") + "/embed"
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def _embed(self, texts: list[str], kind: str, request_timeout_s: float | None = None) -> list[list[float]]:
        kw = {"timeout": request_timeout_s} if request_timeout_s else {}
        resp = await self._client.post(self._url, json={"texts": texts, "kind": kind}, **kw)
        if resp.status_code != 200:
            raise EmbedderError(f"embedder returned HTTP {resp.status_code}")
        vectors = resp.json().get("vectors") or []
        if len(vectors) != len(texts) or any(len(v) != VECTOR_DIM for v in vectors):
            raise EmbedderError("embedder returned an unexpected shape")
        return [[float(x) for x in v] for v in vectors]

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "query"))[0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """``search_document:`` vectors, in batches the helper accepts."""
        out: list[list[float]] = []
        for i in range(0, len(texts), DOCUMENT_BATCH):
            out.extend(await self._embed(texts[i:i + DOCUMENT_BATCH], "document", DOCUMENT_TIMEOUT_S))
        return out

    async def aclose(self) -> None:
        await self._client.aclose()
