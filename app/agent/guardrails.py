"""Limits enforced in code. The prompt asks the model to behave; these make sure.

    user text  -> check_message()  size, rate, conversation length  (no model call if blocked)
               -> is_flagged()     OpenAI moderation
    write call -> check_write()    emails, guests, notes, dates, known uids, writes per hour
"""
from __future__ import annotations

import logging
import re
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Callable

import openai

log = logging.getLogger(__name__)

MODERATION_MODEL = "omni-moderation-latest"

EMAIL_RE = re.compile(r"^[^@\s<>\"']+@[^@\s<>\"']+\.[A-Za-z]{2,}$")


@dataclass(frozen=True)
class Limits:
    max_message_chars: int = 2000
    messages_per_minute: int = 12
    max_user_turns: int = 50  # per conversation; bounds the cost of one long chat
    writes_per_hour: int = 10  # bookings + cancels + reschedules that actually ran
    booking_horizon_days: int = 180
    max_guests: int = 10
    max_notes_chars: int = 1000
    max_name_chars: int = 100
    moderation: bool = True


# Fixed replies: no model call, so nothing to argue with.
TOO_LONG = "That message is too long. Please keep it under {n} characters."
TOO_FAST = "You're sending messages too quickly. Please wait a moment and try again."
TOO_MANY_TURNS = "This conversation has gotten long. Reload the page (or type /reset in the terminal) to start fresh."
FLAGGED = "I can't help with that. I can help you book, view, cancel or reschedule meetings."


class Guardrails:
    """Per-conversation state for the limits above."""

    def __init__(self, limits: Limits | None = None, clock: Callable[[], float] = time.monotonic):
        self.limits = limits or Limits()
        self._clock = clock
        self._recent_messages: deque[float] = deque()
        self._recent_writes: deque[float] = deque()
        self._turns = 0

    def check_message(self, text: str) -> str | None:
        """None if the message may go on, else the reply to show."""
        lim = self.limits
        if len(text) > lim.max_message_chars:
            return TOO_LONG.format(n=lim.max_message_chars)
        now = self._clock()
        _drop_older_than(self._recent_messages, now - 60)
        if len(self._recent_messages) >= lim.messages_per_minute:
            return TOO_FAST
        if self._turns >= lim.max_user_turns:
            return TOO_MANY_TURNS
        self._recent_messages.append(now)
        self._turns += 1
        return None

    def reset(self) -> None:
        self._turns = 0  # rate windows stay: starting over must not dodge the rate limit

    def check_write(
        self, name: str, args: dict[str, Any], today: date, knows_booking: Callable[[str], bool]
    ) -> str | None:
        """None if the change may go to the user for confirmation, else an error for the model."""
        lim = self.limits
        _drop_older_than(self._recent_writes, self._clock() - 3600)
        if len(self._recent_writes) >= lim.writes_per_hour:
            return f"Limit reached: at most {lim.writes_per_hour} calendar changes per hour. Tell the user to try later."

        if name == "create_booking":
            return (
                _check_name(args.get("attendee_name"), lim.max_name_chars)
                or _check_email(args.get("attendee_email"), "attendee_email")
                or _check_guests(args.get("guests"), lim.max_guests)
                or _check_notes(args.get("notes"), lim.max_notes_chars)
                or _check_horizon(args.get("start"), today, lim.booking_horizon_days)
            )

        # Only bookings that list_bookings returned in this chat: no made-up or pasted uids.
        uid = args.get("booking_uid")
        if not isinstance(uid, str) or not knows_booking(uid):
            return "Unknown booking_uid. Call list_bookings first and use a uid from its result."
        if name == "reschedule_booking":
            return _check_horizon(args.get("new_start"), today, lim.booking_horizon_days)
        return None

    def record_write(self) -> None:
        self._recent_writes.append(self._clock())


async def is_flagged(llm: Any, text: str) -> bool:
    """Fails open: the write checks and the confirm step still apply if moderation is down."""
    try:
        result = await llm.moderations.create(model=MODERATION_MODEL, input=text)
    except openai.APIError as exc:
        log.warning("Moderation check failed, allowing message: %r", exc)
        return False
    return any(getattr(r, "flagged", False) for r in result.results)


def clean(text: str) -> str:
    """Drop invisible characters, which can hide text from people but not from the model."""
    return "".join(
        ch for ch in text if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cf")
    ).strip()


def _drop_older_than(window: deque[float], cutoff: float) -> None:
    while window and window[0] <= cutoff:
        window.popleft()


def _check_email(value: Any, field: str) -> str | None:
    if not isinstance(value, str) or not EMAIL_RE.match(value):
        return f"{field} is not a valid email address. Ask the user for it."
    return None


def _check_name(value: Any, max_chars: int) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return "attendee_name is required. Ask the user for it."
    if len(value) > max_chars:
        return f"attendee_name is longer than {max_chars} characters."
    return None


def _check_guests(guests: Any, max_guests: int) -> str | None:
    if guests is None:
        return None
    if not isinstance(guests, list) or len(guests) > max_guests:
        return f"At most {max_guests} guests per booking."
    for g in guests:
        if err := _check_email(g, "guest"):
            return err
    return None


def _check_notes(notes: Any, max_chars: int) -> str | None:
    if notes is not None and (not isinstance(notes, str) or len(notes) > max_chars):
        return f"notes must be at most {max_chars} characters."
    return None


def _check_horizon(start: Any, today: date, days: int) -> str | None:
    try:
        day = date.fromisoformat(str(start)[:10])
    except ValueError:
        return "Start must look like YYYY-MM-DDTHH:MM."
    if day > today + timedelta(days=days):
        return f"Bookings can be at most {days} days ahead."
    return None
