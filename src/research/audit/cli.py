"""``research-audit``: the writer and mirror services, the nightly export, and verification.

    research-audit writer   [--state DIR] [--socket PATH]   (systemd passes the socket on the droplet)
    research-audit mirror   [--state DIR]                    Slack mirror; tokens from the slack.env credential
    research-audit export   [--state DIR] [--socket PATH]    targets from AUDIT_EXPORT_TARGETS
    research-audit verify   [--state DIR | --export DIR] [--key BASE64 | --key-file PATH] [--json]
    research-audit status   [--socket PATH]

Secrets are read from env files (KEY=VALUE lines) under ``$CREDENTIALS_DIRECTORY``; they are never
taken from the command line and never printed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections.abc import Mapping
from pathlib import Path

from research.audit.chain import Report, Signer, fingerprint
from research.audit.export import ExportState, export, parse_targets, verify_export
from research.audit.log import AuditLog
from research.audit.slack import Mirror, MirrorState, SlackClient
from research.audit.writer import Writer, request, serve, systemd_socket

DEFAULT_STATE = Path("/var/lib/research-audit")
DEFAULT_SOCKET = Path("/run/research-audit.sock")


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines; no shell evaluation."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip().removeprefix("export ").strip()] = value.strip().strip("'\"")
    return out


def credentials(name: str) -> dict[str, str]:
    root = os.environ.get("CREDENTIALS_DIRECTORY")
    return read_env_file(Path(root) / name) if root else {}


def config(name: str) -> Mapping[str, str]:
    return {**os.environ, **credentials(name)}


def paths(state: Path) -> dict[str, Path]:
    return {"log": state / "log.sqlite", "mirror": state / "events.jsonl", "key": state / "keys" / "checkpoint.key",
            "pub": state / "keys" / "checkpoint.pub", "slack": state / "mirror.sqlite",
            "exports": state / "exports.sqlite"}


def open_readonly(state: Path) -> AuditLog:
    p = paths(state)
    return AuditLog(p["log"], mirror_path=p["mirror"], readonly=True)


def pinned_key(args: argparse.Namespace, state: Path | None) -> str | None:
    if args.key:
        return args.key
    if args.key_file:
        return Path(args.key_file).read_text().strip()
    if state is not None and paths(state)["pub"].exists():
        return paths(state)["pub"].read_text().strip()
    return None


async def run_writer(args: argparse.Namespace) -> None:
    p = paths(args.state)
    audit = AuditLog(p["log"], mirror_path=p["mirror"])
    signer = Signer.load_or_create(p["key"])
    logging.info("audit writer up; checkpoint key %s", fingerprint(signer.public_key))
    await serve(Writer(audit, signer, args.state), sock=systemd_socket(), path=args.socket)


async def run_mirror(args: argparse.Namespace) -> None:
    cfg = config("slack.env")
    audit = open_readonly(args.state)
    slack = SlackClient(cfg.get("SLACK_BOT_TOKEN") or None, cfg.get("SLACK_APP_TOKEN") or None)
    invite = [u for u in cfg.get("AUDIT_SLACK_INVITE", "").split(",") if u.strip()]
    mirror = Mirror(audit, MirrorState(paths(args.state)["slack"]), slack, args.state, invite=invite)
    key = pinned_key(args, args.state)

    def fresh() -> Report:
        return open_readonly(args.state).verify(key)

    if not slack.configured:
        logging.warning("SLACK_BOT_TOKEN is not set; the mirror waits (events stay queued in the log)")
    tasks = [mirror.run(), mirror.alert_loop(fresh)]
    if slack.socket_mode:
        tasks.append(mirror.socket_mode(lambda: fresh().summary()))
    await asyncio.gather(*tasks)


async def run_export(args: argparse.Namespace) -> int:
    cfg = config("audit.env")
    targets = parse_targets(cfg.get("AUDIT_EXPORT_TARGETS", ""), cfg)
    if not targets:
        print("AUDIT_EXPORT_TARGETS is empty", file=sys.stderr)
        return 2
    resp = await request(args.socket, {"op": "checkpoint"})
    if not resp.get("ok"):
        print(f"checkpoint failed: {resp.get('error')}", file=sys.stderr)
        return 1
    audit = open_readonly(args.state)
    cps = audit.checkpoints()
    results = export(audit, cps[-1] if cps else None, targets, ExportState(paths(args.state)["exports"]))
    failed = False
    for r in results:
        print(json.dumps({"target": r.target, "written": r.written, "error": r.error}))
        failed |= r.error is not None
    return 1 if failed else 0


def run_verify(args: argparse.Namespace) -> int:
    if args.export:
        report = verify_export(Path(args.export), pinned_key(args, None))
    else:
        report = open_readonly(args.state).verify(pinned_key(args, args.state))
    if args.json:
        print(json.dumps(report.to_dict(), indent=1))
    else:
        print(report.summary())
        if report.public_key:
            print(f"checkpoint key {fingerprint(report.public_key)}")
    return 0 if report.ok else 1


async def run_status(args: argparse.Namespace) -> int:
    resp = await request(args.socket, {"op": "status"})
    print(json.dumps(resp, indent=1))
    return 0 if resp.get("ok") else 1


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(prog="research-audit")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("writer", "mirror", "export", "verify", "status"):
        p = sub.add_parser(name)
        p.add_argument("--state", type=Path, default=Path(os.environ.get("AUDIT_STATE_DIR", DEFAULT_STATE)))
        p.add_argument("--socket", type=Path, default=Path(os.environ.get("AUDIT_SOCKET", DEFAULT_SOCKET)))
        p.add_argument("--key", help="pinned checkpoint public key (base64)")
        p.add_argument("--key-file", help="file holding the pinned checkpoint public key")
        if name == "verify":
            p.add_argument("--export", help="verify a directory of exported bundles instead of the live log")
            p.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    match args.cmd:
        case "writer":
            asyncio.run(run_writer(args))
            return 0
        case "mirror":
            asyncio.run(run_mirror(args))
            return 0
        case "export":
            return asyncio.run(run_export(args))
        case "verify":
            return run_verify(args)
        case "status":
            return asyncio.run(run_status(args))
    return 2


if __name__ == "__main__":
    sys.exit(main())
