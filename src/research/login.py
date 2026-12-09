"""One-click dashboard sign-in: a one-time login code in the URL fragment, exchanged for a short-lived session.

The CLI holds the long-lived RESEARCH_API_TOKEN and asks the API for a code; the browser opens
``/library#login=<code>``. Fragments are never sent to a server, so the code stays out of access logs, and it is
single-use and expires in a minute. The page trades it for a session token that expires on its own and dies with
the API process. The long-lived token never appears in a URL. Only hashes are kept in memory.
"""

from __future__ import annotations

import hashlib
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field

CODE_TTL_S = 60.0
SESSION_TTL_S = 12 * 3600.0
MAX_PENDING_CODES = 20
MAX_SESSIONS = 200


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


@dataclass
class LoginBroker:
    clock: Callable[[], float] = time.monotonic
    _codes: dict[str, float] = field(default_factory=dict)
    _sessions: dict[str, float] = field(default_factory=dict)

    def _prune(self) -> None:
        now = self.clock()
        self._codes = {k: v for k, v in self._codes.items() if v > now}
        self._sessions = {k: v for k, v in self._sessions.items() if v > now}

    def issue_code(self) -> str:
        self._prune()
        while len(self._codes) >= MAX_PENDING_CODES:
            self._codes.pop(min(self._codes, key=self._codes.__getitem__))
        code = secrets.token_urlsafe(32)
        self._codes[_digest(code)] = self.clock() + CODE_TTL_S
        return code

    def exchange(self, code: str) -> str | None:
        """Single use: the code is gone after the first attempt, valid or not expired."""
        self._prune()
        if self._codes.pop(_digest(code), None) is None:
            return None
        while len(self._sessions) >= MAX_SESSIONS:
            self._sessions.pop(min(self._sessions, key=self._sessions.__getitem__))
        session = secrets.token_urlsafe(32)
        self._sessions[_digest(session)] = self.clock() + SESSION_TTL_S
        return session

    def valid_session(self, token: str) -> bool:
        expires = self._sessions.get(_digest(token))
        return expires is not None and expires > self.clock()
