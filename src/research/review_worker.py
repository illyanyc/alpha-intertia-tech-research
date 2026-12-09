"""The reviewer process (``research-reviewer``). Separate from the service, with no git token and
no provider keys in its environment; it refuses to start if it finds one. Model calls go through the
service's ``/internal/review/complete`` proxy with a reviewer-only token. With the lab on, the
faculty audit follows the chair's proposal: the independent reader goes through the same proxy and
the verdict is written to ``reviews/{epoch_id}.faculty.json``.

    python -m research.review_worker --records state/records --out reviews --watch
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path

import httpx

from research.agents.review import run_review, write_proposal
from research.epoch import EpochRecord
from research.lab.faculty import CHAIR_ROLE, run_faculty, write_verdict
from research.models_client import Routing

log = logging.getLogger("research.review_worker")

FORBIDDEN_ENV = (
    "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "TURBOPUFFER_API_KEY",
    "MODAL_TOKEN_ID", "MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET", "LEANSTRAL_URL", "EMBEDDER_TOKEN",
    "RESEARCH_API_TOKEN", "RESEARCH_DEVELOPER_TOKEN", "RESEARCH_BOT_GITHUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN",
    "DIGITALOCEAN_TOKEN", "DIGITALOCEAN_ACCESS_TOKEN", "SPACES_SECRET_KEY", "SPACES_KEY_ID", "MODAL_TOKEN_SECRET",
)


class ReviewerEnvironmentError(RuntimeError):
    pass


def assert_clean_environment(env: dict[str, str] | None = None) -> None:
    env = dict(os.environ) if env is None else env
    found = sorted(name for name in FORBIDDEN_ENV if env.get(name))
    if found:
        raise ReviewerEnvironmentError(f"reviewer must not hold these credentials: {', '.join(found)}")


class HttpReviewModel:
    def __init__(self, base_url: str, token: str, *, client: httpx.AsyncClient | None = None) -> None:
        self._url = base_url.rstrip("/") + "/internal/review/complete"
        self._headers = {"Authorization": f"Bearer {token}"}
        self._client = client or httpx.AsyncClient(timeout=600)

    async def complete(self, epoch_id: str, system: str, user: str, *, role: str = CHAIR_ROLE) -> str:
        resp = await self._client.post(self._url, headers=self._headers,
                                       json={"epoch_id": epoch_id, "system": system, "user": user, "role": role})
        resp.raise_for_status()
        return resp.json()["text"]


def pending(records: Path, out: Path) -> list[Path]:
    if not records.exists():
        return []
    def reviewed(p: Path) -> bool:
        return (out / f"{p.name.removesuffix('.record.json')}.json").exists()

    todo = [p for p in records.glob("*.record.json") if not reviewed(p)]
    return sorted(todo, key=lambda p: p.stat().st_mtime)


async def review_once(model: HttpReviewModel, records: Path, out: Path,
                      routing: Routing | None = None) -> list[Path]:
    routing = routing or Routing.load()
    written = []
    for path in pending(records, out):
        record = EpochRecord.model_validate_json(path.read_text())
        if record.outcome in (None, "error", "budget"):
            continue
        proposal = await run_review(model, record)
        verdict = await run_faculty(model, record, proposal, routing)
        if verdict is not None:
            written.append(write_verdict(out, verdict))
            log.info("faculty %s: counts=%s ships=%s needs_owner=%s", record.epoch_id, verdict.counts,
                     verdict.ships, verdict.needs_owner)
        # The proposal is written last: its file marks the epoch as reviewed.
        written.append(write_proposal(out, proposal))
        log.info("review %s: %d failed, adopt=%s", record.epoch_id, len(proposal.failed), proposal.adopt)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("state/records"))
    parser.add_argument("--out", type=Path, default=Path("reviews"))
    parser.add_argument("--service", default=os.environ.get("RESEARCH_SERVICE_URL", "http://127.0.0.1:8710"))
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    token = os.environ.pop("RESEARCH_REVIEWER_TOKEN", "")
    assert_clean_environment()
    if not token:
        raise SystemExit("RESEARCH_REVIEWER_TOKEN is required")
    model = HttpReviewModel(args.service, token)

    async def loop() -> None:
        while True:
            await review_once(model, args.records, args.out)
            if not args.watch:
                return
            await asyncio.sleep(30)

    asyncio.run(loop())


if __name__ == "__main__":
    main()
