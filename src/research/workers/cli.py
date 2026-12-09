"""``research-worker``: register this machine as an execution target, run it, check it.

    research-worker register --url https://research-agent.tail726efa.ts.net --name mac-mini
    research-worker run          # what the launchd agent runs
    research-worker status       # control plane, keychain token, registration, heartbeat
    research-worker check        # exit 0 when the stored token is valid (the setup script's idempotency)
    research-worker deregister   # revoke this worker's token and delete it from the keychain

The registration code is read from the terminal without echo (or from stdin when piped), traded for
a worker token, and the token goes straight into the login keychain. Nothing secret is written to
``~/.config/research/worker.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import logging
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path

from research.workers import system
from research.workers.agent import DEFAULT_CONFIG, WorkerAgent, WorkerConfig
from research.workers.client import ControlPlane

log = logging.getLogger("research.workers.cli")


def read_code() -> str:
    if sys.stdin.isatty():
        return getpass.getpass("Registration code (dashboard: Execution, Registration code; input hidden): ").strip()
    return sys.stdin.readline().strip()


async def _valid(cfg: WorkerConfig) -> bool:
    token = system.read_token(cfg.name)
    if not token:
        return False
    cp = ControlPlane(cfg.control_url, token)
    try:
        me = await cp.me()
        return me.name == cfg.name and not me.revoked
    except Exception:  # noqa: BLE001 - unreachable or rejected both mean "not usable now"
        return False
    finally:
        await cp.close()


async def register(cfg: WorkerConfig, config_path: Path, *, force: bool) -> int:
    if not force and await _valid(cfg):
        cfg.save(config_path)
        print(f"already registered as {cfg.name}; token in the keychain is valid")
        return 0
    code = read_code()
    if not code:
        print("no registration code given", file=sys.stderr)
        return 2
    cp = ControlPlane(cfg.control_url)
    try:
        reply = await cp.register(code, cfg.name, system.platform_line())
    except Exception as exc:  # noqa: BLE001 - report the control plane's reason and stop
        print(f"registration failed: {exc}", file=sys.stderr)
        return 1
    finally:
        await cp.close()
    system.store_token(cfg.name, reply.token)
    cfg.save(config_path)
    print(f"registered {reply.name} ({reply.worker_id}); token stored in the login keychain")
    return 0


async def status(cfg: WorkerConfig) -> int:
    ok = True
    token = system.read_token(cfg.name)
    cp = ControlPlane(cfg.control_url, token)
    try:
        try:
            await cp.healthz()
            print(f"control plane   ok        {cfg.control_url}")
        except Exception as exc:  # noqa: BLE001
            print(f"control plane   FAILED    {cfg.control_url}: {exc}")
            return 1
        print(f"keychain token  {'ok' if token else 'MISSING'}")
        if not token:
            return 1
        try:
            me = await cp.me()
        except Exception as exc:  # noqa: BLE001
            print(f"registration    FAILED    {exc}")
            return 1
        age = (datetime.now(UTC) - me.last_heartbeat).total_seconds() if me.last_heartbeat else None
        print(f"registration    ok        {me.name} ({me.id})")
        print(f"heartbeat       {'online' if me.online else 'offline'}   "
              + (f"last {age:.0f}s ago" if age is not None else "never"))
        if me.heartbeat:
            s = me.heartbeat.stats
            print(f"sandbox         {me.heartbeat.sandbox or '-'}   lean {'yes' if me.heartbeat.lean else 'no'}   "
                  f"cpu {s.cpu_percent}%   ram {s.ram_used_mb}/{s.ram_total_mb} MB   rev {me.heartbeat.git_rev[:12]}")
        ok = me.online
    finally:
        await cp.close()
    return 0 if ok else 3


async def deregister(cfg: WorkerConfig) -> int:
    token = system.read_token(cfg.name)
    if token:
        cp = ControlPlane(cfg.control_url, token)
        try:
            await cp.deregister()
            print("token revoked on the control plane")
        except Exception as exc:  # noqa: BLE001 - still remove the local token
            print(f"could not revoke on the control plane ({exc}); revoke it from the dashboard")
        finally:
            await cp.close()
    print("keychain token deleted" if system.delete_token(cfg.name) else "no keychain token")
    return 0


async def run(cfg: WorkerConfig) -> int:
    token = system.read_token(cfg.name)
    if not token:
        log.error("no worker token in the keychain for %s; run scripts/setup-mac-worker.sh", cfg.name)
        return 78  # EX_CONFIG: launchd's ThrottleInterval keeps this from spinning
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    cp = ControlPlane(cfg.control_url, token)
    try:
        log.info("worker %s polling %s", cfg.name, cfg.control_url)
        await WorkerAgent(cfg, cp).run_forever(stop)
    finally:
        await cp.close()
    return 0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="research-worker", description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--url", required=True)
    reg.add_argument("--name", required=True)
    reg.add_argument("--app-dir", type=Path, default=Path.cwd())
    reg.add_argument("--state-dir", type=Path, default=None)
    reg.add_argument("--sandbox-root", type=Path, default=None)
    reg.add_argument("--lean", action="store_true")
    reg.add_argument("--force", action="store_true", help="register again even if the stored token works")
    for name in ("run", "status", "check", "deregister"):
        sub.add_parser(name)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.cmd == "register":
        app_dir = args.app_dir.resolve()
        cfg = WorkerConfig(control_url=args.url.rstrip("/"), name=args.name, app_dir=app_dir,
                           state_dir=(args.state_dir or app_dir / "state" / "worker").resolve(),
                           sandbox_root=args.sandbox_root.resolve() if args.sandbox_root else None, lean=args.lean)
        sys.exit(asyncio.run(register(cfg, args.config, force=args.force)))
    if not args.config.exists():
        print(f"{args.config} not found; run scripts/setup-mac-worker.sh", file=sys.stderr)
        sys.exit(78)
    cfg = WorkerConfig.load(args.config)
    match args.cmd:
        case "run":
            sys.exit(asyncio.run(run(cfg)))
        case "status":
            sys.exit(asyncio.run(status(cfg)))
        case "check":
            sys.exit(0 if asyncio.run(_valid(cfg)) else 1)
        case "deregister":
            sys.exit(asyncio.run(deregister(cfg)))
        case other:
            raise AssertionError(f"unhandled command {other}")
