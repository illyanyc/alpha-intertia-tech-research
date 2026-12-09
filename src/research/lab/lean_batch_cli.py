"""``research-lean-batch``: run the Leanstral queue once. Exits at once while the batch is disabled.

Run it from cron or a timer after the day's epochs. Returned proofs are compiled in the sandbox when
``SANDBOX_TRANSPORT`` is set; otherwise they stay unverified.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging

from research.config import Settings
from research.gates import SandboxGates
from research.lab.lean_batch import HttpLeanstralBackend, LeanBatchQueue, LeanBatchRun, run_nightly
from research.models_client import Routing
from research.runtime import build_gates
from research.spend import Caps, PriceTable, SpendLedger


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    logging.basicConfig(level=logging.INFO)
    settings = Settings.from_env()
    cfg = Routing.load().lean_batch
    if not cfg.enabled:
        print(json.dumps(LeanBatchRun(status="disabled").model_dump()))
        return
    backend = None
    if settings.leanstral_url and settings.modal_proxy_token_id and settings.modal_proxy_token_secret:
        backend = HttpLeanstralBackend(settings.leanstral_url.get_secret_value(),
                                       settings.modal_proxy_token_id.get_secret_value(),
                                       settings.modal_proxy_token_secret.get_secret_value())
    gates, _ = build_gates(settings)
    sandbox = gates.sandbox if isinstance(gates, SandboxGates) else None

    async def go() -> LeanBatchRun:
        ledger = await SpendLedger(PriceTable.load(), Caps.load(), settings.state_dir / "spend.sqlite").open()
        try:
            return await run_nightly(LeanBatchQueue(settings.state_dir / "lean-batch"), backend, ledger, cfg,
                                     sandbox=sandbox)
        finally:
            await ledger.close()

    print(json.dumps(asyncio.run(go()).model_dump()))


if __name__ == "__main__":
    main()
