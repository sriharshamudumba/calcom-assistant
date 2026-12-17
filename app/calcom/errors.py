from __future__ import annotations

from typing import Any

_HINTS = {
    401: "the cal.com API key was rejected",
    403: "the cal.com API key is not allowed to do that",
    404: "cal.com could not find that item",
    409: "that conflicts with an existing booking",
    429: "cal.com is rate-limiting requests; try again shortly",
}


class CalComError(Exception):
    """Any failure talking to cal.com, with a message meant for people."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code

    @classmethod
    def from_response(cls, status_code: int, body: Any) -> CalComError:
        parts = [p for p in (_HINTS.get(status_code), _detail(body)) if p]
        return cls(f"cal.com error {status_code}: " + ("; ".join(parts) or "request failed"), status_code)


def _detail(body: Any) -> str | None:
    """cal.com puts the message in a few different places."""
    if not isinstance(body, dict):
        return None
    err = body.get("error")
    detail = err.get("message") or err.get("details") if isinstance(err, dict) else err
    detail = detail or body.get("message")
    return str(detail) if detail else None