"""Modal: an optional burst backend. Not deployed by default; nothing here runs until Illya runs
``modal deploy deploy/modal/modal_app.py`` with his own token.

What runs here, and why:
* ``sandbox_job``: a notebook job inside a Modal Sandbox (gVisor) with ``block_network=True`` and no
  secrets attached. It is the same job file contract as the sandbox droplet, for bursts or for when
  the $48 droplet is off. Lean stays on the droplet, because Mathlib is baked into that image.
* ``embed_batch``: bulk document embedding for ingest on the runbook stack (Python 3.12,
  ``transformers==4.48.3``, fp32 ONNX nomic-embed-text-v1.5) in place of the $336/month
  CPU-Optimized droplet. It returns vectors; the service's ``POST /items`` writes them.

The agent service, its keys, and the dashboard never run on Modal.

    pip install modal && modal token new
    modal run deploy/modal/modal_app.py::smoke
    modal deploy deploy/modal/modal_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
app = modal.App("alpha-inertia-research")

kernel_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "sandbox" / "requirements.txt"))
)

embed_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "embedder" / "requirements.txt"))
    .add_local_python_source("embedder")
)


@app.function(image=kernel_image, timeout=900)
def sandbox_job(notebook_code: str, runs: list[dict[str, float]], timeout_s: int = 600) -> list[dict[str, object]]:
    """Run one notebook (as its code cells) once per input set in a network-blocked Modal Sandbox."""
    results: list[dict[str, object]] = []
    for inputs in runs:
        sb = modal.Sandbox.create(app=app, image=kernel_image, block_network=True, timeout=timeout_s, secrets=[])
        try:
            with sb.open("/tmp/notebook.py", "w") as f:  # noqa: S108 - path inside the isolated sandbox
                f.write(notebook_code)
            with sb.open("/tmp/inputs.json", "w") as f:  # noqa: S108
                f.write(json.dumps(inputs))
            proc = sb.exec("bash", "-c", "cd /tmp && env -i PATH=/usr/local/bin:/usr/bin:/bin python notebook.py")
            proc.wait()
            results.append({"exit_code": proc.returncode, "stdout": proc.stdout.read()[-64_000:],
                            "stderr": proc.stderr.read()[-16_000:]})
        finally:
            sb.terminate()
    return results


@app.function(image=embed_image, cpu=8, memory=16384, timeout=3600)
def embed_batch(texts: list[str], kind: str = "document") -> list[list[float]]:
    from embedder.server import embed  # noqa: PLC0415 - exists only inside the Modal image

    return embed(texts, kind).tolist()


@app.local_entrypoint()
def smoke() -> None:
    code = "import json\nx = json.load(open('inputs.json'))['x']\nprint(json.dumps({'double': x * 2}))"
    print(sandbox_job.remote(code, [{"x": 2.0}, {"x": 3.0}]))
