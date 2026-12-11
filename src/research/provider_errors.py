"""Classify provider refusals that retrying will not fix: billing, credit and quota errors."""

from __future__ import annotations

import re

_BILLING = re.compile(
    r"credit balance|billing|insufficient[_ ]quota|quota (?:exceeded|exhausted)|exceeded your (?:current )?quota|"
    r"usage limits?|spend(?:ing)? limit|payment required|purchase credits",
    re.I,
)


def billing_error(exc: BaseException) -> str | None:
    """The provider's message when ``exc`` is a billing, credit or quota refusal; None otherwise.
    Plain rate limits (retry later) are not billing errors."""
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    text = str(exc)
    if status == 402 or _BILLING.search(text):
        return text[:500]
    return None


def billing_message(text: str) -> bool:
    """A recorded error string (an epoch record's ``error``) that is a provider billing refusal."""
    return bool(text) and (bool(_BILLING.search(text)) or "402 " in text[:200])
