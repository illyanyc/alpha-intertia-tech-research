"""Leanstral 1.5 on one Modal H200: the optional nightly Lean batch. NOT deployed by default.

Leanstral's hosted API was retired on 30 Sep 2026, so it is self-hosted. Nothing here runs until
Illya deploys it with his own token and turns the batch on:

    pip install modal && modal token new
    modal deploy deploy/modal/leanstral_app.py
    # then: LEANSTRAL_URL=<the printed prove endpoint>, MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in .env,
    # and [lean_batch] enabled = true in config/models.toml

The endpoint takes locked Lean statements only and returns proof bodies. It holds no provider keys
and no corpus text. Proofs are compiled on the sandbox droplet before anything counts. The function
has a hard 10-minute limit and scales to zero, so an idle night costs nothing.
"""

from __future__ import annotations

import modal

MODEL_ID = "mistralai/Leanstral-1.5-119B-A6B"
MAX_SECONDS = 600

app = modal.App("alpha-inertia-leanstral")
weights = modal.Volume.from_name("leanstral-weights", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.2", "huggingface_hub[hf_transfer]==0.36.0", "fastapi[standard]==0.121.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

PROMPT = (
    "Prove the following Lean 4 statement with Mathlib. Return only the proof term or tactic block that "
    "follows `:=`. Do not use sorry, admit, or new axioms.\n\n{statement}\n"
)


@app.cls(image=image, gpu="H200", volumes={"/weights": weights}, timeout=MAX_SECONDS, scaledown_window=60,
         max_containers=1)
class Leanstral:
    @modal.enter()
    def load(self) -> None:
        from vllm import LLM  # noqa: PLC0415 - exists only inside the Modal image

        self.llm = LLM(model=MODEL_ID, download_dir="/weights", quantization="fp8", max_model_len=32768)

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    def prove(self, body: dict) -> dict:
        from vllm import SamplingParams  # noqa: PLC0415 - exists only inside the Modal image

        statements = [str(s) for s in body.get("statements", [])][:64]
        params = SamplingParams(temperature=0.6, max_tokens=8192, n=4)
        outputs = self.llm.generate([PROMPT.format(statement=s) for s in statements], params)
        results = []
        for statement, out in zip(statements, outputs, strict=True):
            candidates = [c.text.strip() for c in out.outputs if c.text.strip()]
            results.append({"statement": statement, "proof": candidates[0] if candidates else None,
                            "error": None if candidates else "no candidate"})
        return {"results": results}
