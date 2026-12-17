"""A calendar change waiting for the user's yes or no.

The model's write call is stored as-is and only run after "yes", so the user
approves exactly what runs. The model's function call stays open until then.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any

PENDING_TTL_SECONDS = 10 * 60  # after this, availability may have changed


@dataclass(frozen=True)
class HeldCall:
    call_id: str
    name: str
    args: dict[str, Any]
    summary: str


@dataclass
class PendingAction:
    calls: tuple[HeldCall, ...]
    created_at: float
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    @property
    def summaries(self) -> list[str]:
        return [c.summary for c in self.calls]

    def prompt(self) -> str:
        lines = "\n".join(f"- {s}" for s in self.summaries)
        return f"Please confirm:\n{lines}\n\nReply yes to go ahead or no to stop."

    def expired(self, now: float) -> bool:
        return now - self.created_at > PENDING_TTL_SECONDS


# What the model is told when a held call does not run.
DECLINED = {"not_run": True, "message": "The user declined this change. Nothing was changed."}
SUPERSEDED = {
    "not_run": True,
    "message": "The user sent a new message instead of confirming, so nothing was changed. "
    "Follow their new message.",
}
EXPIRED = {"not_run": True, "message": "The confirmation timed out, so nothing was changed. Offer to try again."}

_YES = {"y", "yes", "yeah", "yep", "sure", "ok", "okay", "confirm", "go ahead", "do it", "yes please"}
_NO = {"n", "no", "nope", "nah", "stop", "don't", "dont", "never mind", "no thanks"}


def parse_yes_no(text: str) -> bool | None:
    """Strict on purpose: "yes but at 3pm" is None, so it goes to the model as a new request."""
    t = re.sub(r"[\s.!]+$", "", text.strip().lower())
    if t in _YES:
        return True
    if t in _NO:
        return False
    return None