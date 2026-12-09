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


class EmbedderError(RuntimeError):
    pass


class HttpEmbedder:
    def __init__(self, base_url: str, *, timeout: float = 10.0, client: httpx.AsyncClient | None = None):
        self._url = base_url.rstrip("/") + "/embed"
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def embed_query(self, text: str) -> list[float]:
        resp = await self._client.post(self._url, json={"texts": [text], "kind": "query"})
        if resp.status_code != 200:
            raise EmbedderError(f"embedder returned HTTP {resp.status_code}")
        vectors = resp.json().get("vectors") or []
        if len(vectors) != 1 or len(vectors[0]) != VECTOR_DIM:
            raise EmbedderError("embedder returned an unexpected shape")
        return [float(x) for x in vectors[0]]

    async def aclose(self) -> None:
        await self._client.aclose()
