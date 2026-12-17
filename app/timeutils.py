"""Time helpers. The model and the user speak local time; cal.com speaks UTC.
All conversion between the two happens here."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo

Clock = Callable[[], datetime]  # injected so tests can freeze "now"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_local(value: str, tz_name: str) -> datetime:
    """'2026-12-17T14:00' means 2 PM in tz_name. An explicit offset wins."""
    dt = datetime.fromisoformat(value.strip())
    return dt if dt.tzinfo else dt.replace(tzinfo=ZoneInfo(tz_name))


def parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.strip()).astimezone(timezone.utc)


def to_utc_iso(dt: datetime) -> str:
    """The format cal.com expects: '2026-12-17T19:00:00.000Z'."""
    if dt.tzinfo is None:
        raise ValueError("to_utc_iso needs a timezone-aware datetime")
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def to_local(dt: datetime, tz_name: str) -> datetime:
    return dt.astimezone(ZoneInfo(tz_name))


def parse_date(value: str) -> date:
    return date.fromisoformat(value.strip()[:10])


def parse_hhmm(value: str | None) -> time | None:
    return time.fromisoformat(value.strip()) if value else None


def local_day_bounds(day: date, tz_name: str) -> tuple[datetime, datetime]:
    """Midnight to midnight in tz_name. Built from dates, not +24h, so DST days are right."""
    tz = ZoneInfo(tz_name)
    return datetime.combine(day, time(), tz), datetime.combine(day + timedelta(days=1), time(), tz)


def human(dt: datetime) -> str:
    """'Thu Dec 17, 2:00 PM'. Avoids %-d and %-I, which fail on Windows."""
    return f"{dt:%a %b} {dt.day}, {dt.hour % 12 or 12}:{dt:%M} {'AM' if dt.hour < 12 else 'PM'}"


def human_local(iso_utc: str, tz_name: str) -> str:
    return human(to_local(parse_utc(iso_utc), tz_name))


def local_iso(iso_utc: str, tz_name: str) -> str:
    """'2026-12-17T11:00-05:00'"""
    return to_local(parse_utc(iso_utc), tz_name).isoformat(timespec="minutes")