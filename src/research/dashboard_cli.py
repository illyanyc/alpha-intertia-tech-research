"""Open the dashboard already signed in.

    research-dashboard            # the Library
    research-dashboard epochs     # or: chat

Reads RESEARCH_API_TOKEN from the environment, else from the service env file, asks the local API for a one-time
login code, and opens ``http://127.0.0.1:<port>/<page>#login=<code>``. The long-lived token is sent only in an
Authorization header to the local API; it never goes into the URL, the browser, or this command's output.
"""

from __future__ import annotations

import argparse
import os
import sys
import webbrowser
from pathlib import Path

import httpx

DEFAULT_ENV_FILE = Path("~/.config/research/service.env").expanduser()
PAGES = {"library": "/library", "epochs": "/", "chat": "/chat"}


def read_env_value(path: Path, name: str) -> str | None:
    if not path.is_file():
        return None
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and key.strip() == name:
            return value.strip().strip("'\"") or None
    return None


def base_url() -> str:
    if url := os.environ.get("RESEARCH_URL"):
        return url.rstrip("/")
    host = os.environ.get("RESEARCH_BIND_HOST", "127.0.0.1")
    if host in ("0.0.0.0", "::", ""):  # noqa: S104 - a bind address, mapped to loopback for the browser
        host = "127.0.0.1"
    return f"http://{host}:{os.environ.get('RESEARCH_PORT', '8710')}"


def login_url(base: str, page: str, token: str, client: httpx.Client) -> str:
    resp = client.post(f"{base}/auth/login-code", headers={"Authorization": f"Bearer {token}"})
    resp.raise_for_status()
    return f"{base}{PAGES[page]}#login={resp.json()['code']}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Open the research dashboard signed in.")
    parser.add_argument("page", nargs="?", choices=sorted(PAGES), default="library")
    parser.add_argument("--env-file", type=Path, default=Path(os.environ.get("RESEARCH_ENV_FILE", DEFAULT_ENV_FILE)))
    args = parser.parse_args(argv)
    token = os.environ.get("RESEARCH_API_TOKEN") or read_env_value(args.env_file, "RESEARCH_API_TOKEN")
    if not token:
        sys.exit(f"RESEARCH_API_TOKEN is not set and not found in {args.env_file}")
    base = base_url()
    try:
        with httpx.Client(timeout=10) as client:
            url = login_url(base, args.page, token, client)
    except httpx.HTTPStatusError as exc:
        sys.exit(f"the API refused the login request ({exc.response.status_code}); is the token current?")
    except httpx.HTTPError as exc:
        sys.exit(f"cannot reach the research API at {base}: {type(exc).__name__}")
    webbrowser.open(url)
    print(f"Opened {base}{PAGES[args.page]} signed in (one-time code, valid 60 s).")


if __name__ == "__main__":
    main()
