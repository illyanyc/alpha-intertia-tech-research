"""The query/document/image embedder as a Modal web endpoint (``EMBEDDER_URL``).

Same contract as ``embedder/server.py``, which the service's ``HttpEmbedder`` calls:

    POST /embed  {"texts": [...], "kind": "query" | "document"}  -> {"vectors": [[768 floats], ...]}
    POST /embed  {"images_b64": [...], "kind": "image"}           -> {"vectors": [[768 floats], ...]}
    GET  /healthz                                                 -> model ids (no auth)

Models: nomic-ai/nomic-embed-text-v1.5 (``search_query:`` / ``search_document:`` prefixes, mean pooling,
layer norm, L2 normalize) and nomic-ai/nomic-embed-vision-v1.5 (CLS token, L2 normalize). Both share one
768-d space, so a text query can hit a figure or frame. Weights are baked into the image at build time.

CPU only (4 physical cores), scales to zero. Every /embed call needs
``Authorization: Bearer <EMBEDDER_TOKEN>``; the token lives in the Modal Secret ``research-embedder``
and in the service's env file, nowhere else.

    modal secret create research-embedder --from-dotenv <file with EMBEDDER_TOKEN=...>
    modal deploy deploy/modal/embedder_app.py
"""

import base64
import hmac
import io
import os

import modal

TEXT_MODEL = "nomic-ai/nomic-embed-text-v1.5"
VISION_MODEL = "nomic-ai/nomic-embed-vision-v1.5"
PREFIX = {"query": "search_query: ", "document": "search_document: "}
MAX_TEXTS = 64
MAX_TEXTS_GPU = 256
MAX_IMAGES = 16
MAX_TOKENS = 2048

app = modal.App("research-embedder")


def _download() -> None:
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer  # noqa: PLC0415 - image build step

    AutoTokenizer.from_pretrained(TEXT_MODEL)
    AutoModel.from_pretrained(TEXT_MODEL, trust_remote_code=True)
    AutoImageProcessor.from_pretrained(VISION_MODEL)
    AutoModel.from_pretrained(VISION_MODEL, trust_remote_code=True)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("transformers==4.48.3", "einops==0.8.0", "pillow>=10,<12", "fastapi>=0.115,<1")
    .env({"HF_HOME": "/models", "TOKENIZERS_PARALLELISM": "false"})
    .run_function(_download)
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1")
    .pip_install("transformers==4.48.3", "einops==0.8.0", "pillow>=10,<12", "fastapi>=0.115,<1")
    .env({"HF_HOME": "/models", "TOKENIZERS_PARALLELISM": "false"})
    .run_function(_download)
)


class _EmbedderBase:
    """Model code shared by the CPU (queries) and GPU (bulk documents) endpoints."""

    max_texts = MAX_TEXTS

    @modal.enter()
    def load(self) -> None:
        import torch  # noqa: PLC0415 - exists only inside the Modal image
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(8)
        self.tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)
        self.text_model = AutoModel.from_pretrained(TEXT_MODEL, trust_remote_code=True).eval().to(self.device)
        self.processor = AutoImageProcessor.from_pretrained(VISION_MODEL)
        self.vision_model = AutoModel.from_pretrained(VISION_MODEL, trust_remote_code=True).eval().to(self.device)
        if self.device == "cuda":
            self.text_model = self.text_model.half()
            self.vision_model = self.vision_model.half()

    def embed_texts(self, texts: list[str], kind: str) -> list[list[float]]:
        torch, F = self.torch, self.torch.nn.functional
        batch = self.tokenizer([PREFIX[kind] + t for t in texts], padding=True, truncation=True,
                               max_length=MAX_TOKENS, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            hidden = self.text_model(**batch)[0].float()
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        pooled = F.layer_norm(pooled, normalized_shape=(pooled.shape[1],))
        return F.normalize(pooled, p=2, dim=1).cpu().tolist()

    def embed_images(self, images_b64: list[str]) -> list[list[float]]:
        from PIL import Image  # noqa: PLC0415

        torch, F = self.torch, self.torch.nn.functional
        images = [Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB") for b in images_b64]
        inputs = self.processor(images, return_tensors="pt").to(self.device)
        if self.device == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].half()
        with torch.inference_mode():
            cls = self.vision_model(**inputs).last_hidden_state[:, 0].float()
        return F.normalize(cls, p=2, dim=1).cpu().tolist()

    @modal.asgi_app()
    def web(self):  # noqa: ANN201
        # This module must not postpone annotations (PEP 563): FastAPI has to resolve EmbedRequest below.
        from fastapi import FastAPI, Header, HTTPException  # noqa: PLC0415
        from pydantic import BaseModel, Field  # noqa: PLC0415

        token = os.environ["EMBEDDER_TOKEN"]
        limit = self.max_texts
        api = FastAPI(title="research-embedder", docs_url=None, redoc_url=None, openapi_url=None)

        class EmbedRequest(BaseModel):
            texts: list[str] = Field(default_factory=list, max_length=limit)
            images_b64: list[str] = Field(default_factory=list, max_length=MAX_IMAGES)
            kind: str = "query"

        @api.get("/healthz")
        def healthz() -> dict[str, str]:
            return {"text_model": TEXT_MODEL, "vision_model": VISION_MODEL, "device": self.device}

        @api.post("/embed")
        def embed(req: EmbedRequest, authorization: str | None = Header(default=None)) -> dict[str, list]:
            if not authorization or not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
                raise HTTPException(401, "missing or invalid bearer token")
            if req.kind == "image":
                if not req.images_b64:
                    raise HTTPException(422, "images_b64 is required for kind=image")
                return {"vectors": self.embed_images(req.images_b64)}
            if req.kind not in PREFIX or not req.texts:
                raise HTTPException(422, "kind must be query or document, with texts")
            return {"vectors": self.embed_texts(req.texts, req.kind)}

        return api


@app.cls(
    image=image,
    cpu=4.0,
    memory=4096,
    min_containers=0,
    max_containers=2,
    scaledown_window=120,
    timeout=600,
    secrets=[modal.Secret.from_name("research-embedder")],
)
class Embedder(_EmbedderBase):
    """Queries and small jobs: CPU, scales to zero."""


@app.cls(
    image=gpu_image,
    gpu="L4",
    memory=8192,
    min_containers=0,
    max_containers=2,
    scaledown_window=60,
    timeout=900,
    secrets=[modal.Secret.from_name("research-embedder")],
)
class EmbedderGPU(_EmbedderBase):
    """Bulk document embedding (EMBEDDER_BULK_URL): one L4, fp16, larger requests, scales to zero."""

    max_texts = MAX_TEXTS_GPU
