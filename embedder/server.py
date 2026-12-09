"""Query-embedding helper. Runs in its own Python 3.12 venv, on localhost only.

Runbook stack: nomic-ai/nomic-embed-text-v1.5, fp32 ONNX (not the int8 model), 768-d,
L2-normalized, ``search_query:`` prefix for queries and ``search_document:`` for documents.
The 3.14 service talks to this over HTTP and never imports torch or ONNX itself.

    python3.12 -m venv .venv-embed && .venv-embed/bin/pip install -r embedder/requirements.txt
    .venv-embed/bin/uvicorn embedder.server:app --host 127.0.0.1 --port 8711
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

MODEL_ID = "nomic-ai/nomic-embed-text-v1.5"
ONNX_FILE = "onnx/model.onnx"
PREFIX = {"query": "search_query: ", "document": "search_document: "}

app = FastAPI(title="embedder")


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)
    kind: Literal["query", "document"] = "query"


class EmbedResponse(BaseModel):
    vectors: list[list[float]]


@lru_cache(maxsize=1)
def _model() -> tuple[AutoTokenizer, ort.InferenceSession]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    session = ort.InferenceSession(hf_hub_download(MODEL_ID, ONNX_FILE), providers=["CPUExecutionProvider"])
    return tokenizer, session


def embed(texts: list[str], kind: str) -> np.ndarray:
    tokenizer, session = _model()
    batch = tokenizer([PREFIX[kind] + t for t in texts], padding=True, truncation=True,
                      max_length=8192, return_tensors="np")
    feeds = {i.name: batch[i.name].astype(np.int64) for i in session.get_inputs() if i.name in batch}
    hidden = session.run(None, feeds)[0]
    mask = batch["attention_mask"][..., None].astype(np.float32)
    pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
    # Layer norm before L2, as in the nomic multimodal model card; keeps text aligned with
    # nomic-embed-vision-v1.5 and identical to deploy/modal/embedder_app.py.
    pooled = (pooled - pooled.mean(axis=1, keepdims=True)) / np.sqrt(pooled.var(axis=1, keepdims=True) + 1e-5)
    return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)


@app.post("/embed")
def embed_endpoint(req: EmbedRequest) -> EmbedResponse:
    return EmbedResponse(vectors=embed(req.texts, req.kind).tolist())


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"model": MODEL_ID}
