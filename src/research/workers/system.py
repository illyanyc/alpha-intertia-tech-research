"""Local facts for the heartbeat (CPU, RAM, platform) and the worker token in the macOS keychain.

The token is read with ``security find-generic-password -w`` and written through ``security -i`` on
stdin, so it never appears on a command line, in a file, or in a log.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
from pathlib import Path

from research.workers.models import WorkerStats

KEYCHAIN_SERVICE = "com.alphainertia.research.worker"
_SAFE = re.compile(r"^[A-Za-z0-9_-]+$")


def _run(args: list[str], stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(args, input=stdin, capture_output=True, text=True, timeout=30, check=False)  # noqa: S603
    except FileNotFoundError:  # no `security` or `vm_stat` off macOS
        return subprocess.CompletedProcess(args, 127, "", f"{args[0]}: not found")


def ram_mb() -> tuple[int | None, int | None]:
    """(used, total) in MB. macOS: hw.memsize and vm_stat (active, wired, compressed). Linux: /proc/meminfo."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        fields = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in meminfo.read_text().splitlines())}
        total, avail = fields.get("MemTotal"), fields.get("MemAvailable")
        return ((total - avail) // 1024 if total and avail else None), (total // 1024 if total else None)
    if platform.system() != "Darwin":
        return None, None
    try:
        total = int(_run(["sysctl", "-n", "hw.memsize"]).stdout.strip())
        return parse_vm_stat(_run(["vm_stat"]).stdout), total // (1024 * 1024)
    except (ValueError, OSError, subprocess.SubprocessError):
        return None, None


def parse_vm_stat(text: str) -> int | None:
    page = re.search(r"page size of (\d+) bytes", text)
    if not page:
        return None
    counts = {m.group(1): int(m.group(2)) for m in re.finditer(r'^"?([^":]+)"?:\s+(\d+)\.', text, re.M)}
    pages = sum(counts.get(k, 0) for k in ("Pages active", "Pages wired down", "Pages occupied by compressor"))
    return pages * int(page.group(1)) // (1024 * 1024)


def stats() -> WorkerStats:
    cpus = os.cpu_count()
    try:
        load = os.getloadavg()[0]
    except OSError:
        load = None
    used, total = ram_mb()
    cpu = round(min(100.0, 100.0 * load / cpus), 1) if load is not None and cpus else None
    return WorkerStats(cpu_percent=cpu, load_1m=round(load, 2) if load is not None else None, cpu_count=cpus,
                       ram_used_mb=used, ram_total_mb=total)


def platform_line() -> str:
    mac = platform.mac_ver()[0]
    if mac:
        return f"macOS {mac} {platform.machine()}"
    return f"{platform.system()} {platform.release()} {platform.machine()}"


def read_token(account: str) -> str | None:
    out = _run(["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-a", account, "-w"])
    token = out.stdout.strip()
    return token if out.returncode == 0 and token else None


def store_token(account: str, token: str) -> None:
    if not (_SAFE.match(account) and _SAFE.match(token)) or token.startswith("-"):
        raise ValueError("unexpected characters in the worker name or token")
    out = _run(["security", "-i"], stdin=f"add-generic-password -U -s {KEYCHAIN_SERVICE} -a {account} -w {token}\n")
    if out.returncode != 0 or read_token(account) != token:
        raise RuntimeError("could not store the worker token in the login keychain (is it unlocked?)")


def delete_token(account: str) -> bool:
    return _run(["security", "delete-generic-password", "-s", KEYCHAIN_SERVICE, "-a", account]).returncode == 0
