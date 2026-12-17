"""Runs tool calls against cal.com. Converts local times to UTC and back, trims
cal.com's JSON to what the model needs, and never raises: errors become results."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

from .. import timeutils as tu
from ..calcom import CalComClient, CalComError
from .schemas import TOOL_NAMES

MAX_SLOTS_PER_DAY = 12
MAX_SEARCH_DAYS = 31


@dataclass(frozen=True)
class ToolResult:
    content: dict[str, Any]
    is_error: bool = False

    def to_json(self) -> str:
        return json.dumps(self.content, default=str, ensure_ascii=False)


class CalendarTools:
    """Tool calls for one cal.com user. Caches their profile and event types."""

    def __init__(
        self,
        cal: CalComClient,
        *,
        timezone_override: str | None = None,
        clock: tu.Clock = tu.utc_now,
    ):
        self.cal = cal
        self._tz_override = timezone_override
        self._clock = clock
        self._me: dict[str, Any] | None = None
        self._event_types: list[dict[str, Any]] | None = None
        self._lock = asyncio.Lock()  # concurrent tool calls fetch the profile only once
        self._seen_bookings: dict[str, dict[str, Any]] = {}  # uid -> summary

    # ------------------------------------------------------------ user context
    async def profile(self) -> dict[str, Any]:
        if self._me is None:
            async with self._lock:
                if self._me is None:  # another task may have filled it meanwhile
                    self._me = await self.cal.get_me() or {}
        return self._me

    async def timezone(self) -> str:
        if self._tz_override:
            return self._tz_override
        return (await self.profile()).get("timeZone") or "UTC"

    async def event_types(self) -> list[dict[str, Any]]:
        if self._event_types is None:
            username = (await self.profile()).get("username")
            async with self._lock:
                if self._event_types is None:
                    self._event_types = await self.cal.list_event_types(username)
        return self._event_types

    async def now_local(self) -> datetime:
        return tu.to_local(self._clock(), await self.timezone())

    # ---------------------------------------------------------------- dispatch
    async def run(self, name: str, args: dict[str, Any]) -> ToolResult:
        if name not in TOOL_NAMES:
            return ToolResult({"error": f"Unknown tool: {name}"}, is_error=True)
        handler: Callable[..., Awaitable[dict[str, Any]]] = getattr(self, f"_{name}")
        try:
            return ToolResult(await handler(**args))
        except CalComError as exc:
            return ToolResult({"error": str(exc)}, is_error=True)
        except (ValueError, TypeError, KeyError) as exc:  # bad dates, timezones or arguments
            return ToolResult({"error": f"Invalid input for {name}: {exc}"}, is_error=True)

    def knows_booking(self, uid: str) -> bool:
        return uid in self._seen_bookings

    async def describe_action(self, name: str, args: dict[str, Any]) -> str:
        """The sentence shown to the user before a change runs."""
        tz_name = await self.timezone()
        if name == "create_booking":
            et = await self._event_type(args.get("event_type_id"))
            title = (et or {}).get("title", "meeting")
            minutes = args.get("duration_minutes") or (et or {}).get("lengthInMinutes")
            length = f" ({minutes} min)" if minutes else ""
            when = tu.human(tu.parse_local(args["start"], tz_name))
            who = f"{args['attendee_name']} <{args['attendee_email']}>"
            return f'Book "{title}"{length} with {who} on {when}'
        uid = args.get("booking_uid", "")
        seen = self._seen_bookings.get(uid)
        label = f'"{seen["title"]}" on {seen["when"]}' if seen else f"booking {uid}"
        if name == "cancel_booking":
            return f"Cancel {label}"
        if name == "reschedule_booking":
            return f"Move {label} to {tu.human(tu.parse_local(args['new_start'], tz_name))}"
        return name

    # ------------------------------------------------------------------- tools
    async def _list_event_types(self) -> dict[str, Any]:
        return {
            "event_types": [
                {
                    "id": et.get("id"),
                    "title": et.get("title"),
                    "length_minutes": et.get("lengthInMinutes") or et.get("length"),
                    "length_options": et.get("lengthInMinutesOptions") or None,
                    "hidden": et.get("hidden", False),
                }
                for et in await self.event_types()
            ]
        }

    async def _find_available_slots(
        self,
        event_type_id: int,
        start_date: str,
        end_date: str,
        earliest_time: str | None = None,
        latest_time: str | None = None,
        duration_minutes: int | None = None,
        reschedule_booking_uid: str | None = None,
    ) -> dict[str, Any]:
        tz_name = await self.timezone()
        first, last = tu.parse_date(start_date), tu.parse_date(end_date)
        if last < first:
            raise ValueError("end_date is before start_date")
        if (last - first).days >= MAX_SEARCH_DAYS:
            raise ValueError(f"search at most {MAX_SEARCH_DAYS} days at a time")
        earliest, latest = tu.parse_hhmm(earliest_time), tu.parse_hhmm(latest_time)

        range_start = tu.local_day_bounds(first, tz_name)[0]
        range_end = tu.local_day_bounds(last, tz_name)[1]
        now = await self.now_local()
        if range_end <= now:
            return {"timezone": tz_name, "slots_by_day": {}, "note": "That range is in the past."}
        range_start = max(range_start, now)  # never offer times that already passed

        raw = await self.cal.get_slots(
            event_type_id=int(event_type_id),
            start_utc=tu.to_utc_iso(range_start),
            end_utc=tu.to_utc_iso(range_end),
            time_zone=tz_name,
            duration_minutes=duration_minutes,
            booking_uid_to_reschedule=reschedule_booking_uid,
        )

        by_day: dict[str, list[str]] = {}
        total = 0
        for _day, slots in sorted(raw.items()):
            for slot in slots:
                start = slot.get("start") if isinstance(slot, dict) else slot
                if not start:
                    continue
                local = tu.to_local(tu.parse_utc(start), tz_name)
                if earliest and local.time() < earliest:
                    continue
                if latest and local.time() >= latest:
                    continue
                total += 1
                day_slots = by_day.setdefault(local.strftime("%Y-%m-%d (%a)"), [])
                if len(day_slots) < MAX_SLOTS_PER_DAY:
                    day_slots.append(local.strftime("%H:%M"))

        result: dict[str, Any] = {"timezone": tz_name, "slots_by_day": by_day, "total_open_slots": total}
        if not by_day:
            result["note"] = "No open slots in that window."
        return result

    async def _list_bookings(
        self,
        status: str,
        from_date: str | None = None,
        to_date: str | None = None,
        attendee_name: str | None = None,
        attendee_email: str | None = None,
    ) -> dict[str, Any]:
        tz_name = await self.timezone()
        after = before = None
        if from_date:
            after = tu.to_utc_iso(tu.local_day_bounds(tu.parse_date(from_date), tz_name)[0])
        if to_date:
            before = tu.to_utc_iso(tu.local_day_bounds(tu.parse_date(to_date), tz_name)[1])
        bookings = await self.cal.list_bookings(
            status=status,
            after_start_utc=after,
            before_end_utc=before,
            attendee_name=attendee_name,
            attendee_email=attendee_email,
            sort_start="desc" if status == "past" else "asc",
        )
        summaries = [self._summarize(b, tz_name) for b in bookings]
        return {"timezone": tz_name, "count": len(summaries), "bookings": summaries}

    async def _create_booking(
        self,
        event_type_id: int,
        start: str,
        attendee_name: str,
        attendee_email: str,
        attendee_timezone: str | None = None,
        duration_minutes: int | None = None,
        guests: list[str] | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        tz_name = await self.timezone()
        start_dt = tu.parse_local(start, tz_name)
        if start_dt <= self._clock():
            raise ValueError("that start time is in the past")
        if attendee_timezone:
            ZoneInfo(attendee_timezone)  # raises for an unknown name
        payload: dict[str, Any] = {
            "start": tu.to_utc_iso(start_dt),
            "eventTypeId": int(event_type_id),
            "attendee": {
                "name": attendee_name,
                "email": attendee_email,
                "timeZone": attendee_timezone or tz_name,
                "language": "en",
            },
        }
        et = await self._event_type(event_type_id)
        if duration_minutes and et and et.get("lengthInMinutesOptions"):
            payload["lengthInMinutes"] = int(duration_minutes)
        if guests:
            payload["guests"] = guests
        if notes:
            payload["bookingFieldsResponses"] = {"notes": notes}
        booking = _first(await self.cal.create_booking(payload))
        return {"booked": True, "booking": self._summarize(booking, tz_name)}

    async def _cancel_booking(self, booking_uid: str, reason: str | None = None) -> dict[str, Any]:
        tz_name = await self.timezone()
        booking = _first(await self.cal.cancel_booking(booking_uid, reason))
        summary = self._summarize(booking, tz_name) if booking else {"uid": booking_uid}
        return {"cancelled": True, "booking": summary}

    async def _reschedule_booking(
        self, booking_uid: str, new_start: str, reason: str | None = None
    ) -> dict[str, Any]:
        tz_name = await self.timezone()
        start_dt = tu.parse_local(new_start, tz_name)
        if start_dt <= self._clock():
            raise ValueError("that new start time is in the past")
        booking = _first(
            await self.cal.reschedule_booking(
                booking_uid,
                tu.to_utc_iso(start_dt),
                reason=reason,
                rescheduled_by=(await self.profile()).get("email"),
            )
        )
        return {"rescheduled": True, "booking": self._summarize(booking, tz_name)}

    # ----------------------------------------------------------------- helpers
    async def _event_type(self, event_type_id: Any) -> dict[str, Any] | None:
        try:
            wanted = int(event_type_id)
            return next((et for et in await self.event_types() if et.get("id") == wanted), None)
        except (TypeError, ValueError, CalComError):
            return None

    def _summarize(self, b: dict[str, Any], tz_name: str) -> dict[str, Any]:
        start, end = b.get("start"), b.get("end")
        summary = {
            "uid": b.get("uid"),
            "title": b.get("title"),
            "status": b.get("status"),
            "when": tu.human_local(start, tz_name) if start else None,
            "start_local": tu.local_iso(start, tz_name) if start else None,
            "end_local": tu.local_iso(end, tz_name) if end else None,
            "duration_minutes": b.get("duration"),
            "attendees": [
                {"name": a.get("name"), "email": a.get("email")} for a in b.get("attendees") or []
            ],
            "location": b.get("location") or b.get("meetingUrl"),
        }
        if summary["uid"]:
            self._seen_bookings[summary["uid"]] = summary
        return summary


def _first(data: Any) -> dict[str, Any]:
    """Recurring bookings come back as a list; report the first one."""
    if isinstance(data, list):
        return data[0] if data else {}
    return data if isinstance(data, dict) else {}