"""What the model is told about each tool: name, description and JSON Schema for its input.

The shape is OpenAI's Responses API function tool:
    {"type": "function", "name": ..., "description": ..., "parameters": <JSON Schema>}

This file is pure data. The model reads the descriptions to decide which tool to call
and how, so they are written as instructions to it. Running the tools is
executor.py's job.
"""
from __future__ import annotations

from typing import Any

# Tools that change the calendar. Step 5 holds these for the user's confirmation.
WRITE_TOOLS = frozenset({"create_booking", "cancel_booking", "reschedule_booking"})

LOCAL_DATE = "YYYY-MM-DD in the user's timezone"
LOCAL_DATETIME = "YYYY-MM-DDTHH:MM in the user's timezone (no offset)"


def _object(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "list_event_types",
        "description": (
            "List the user's cal.com event types (the kinds of meeting that can be booked, "
            "e.g. '30 min meeting'), with id, title and length in minutes. Call this before "
            "checking availability or booking, to pick the right event type id."
        ),
        "parameters": _object({}, []),
    },
    {
        "type": "function",
        "name": "find_available_slots",
        "description": (
            "Find open start times for an event type between two dates (inclusive), "
            "optionally only within a time-of-day window, e.g. afternoons = 12:00 to 17:00. "
            "All dates and times are in the user's timezone. When looking for a new time for "
            "an existing booking, pass its uid as reschedule_booking_uid so its current slot "
            "counts as free."
        ),
        "parameters": _object(
            {
                "event_type_id": {"type": "integer"},
                "start_date": {"type": "string", "description": LOCAL_DATE},
                "end_date": {"type": "string", "description": LOCAL_DATE + ", inclusive"},
                "earliest_time": {"type": "string", "description": "HH:MM, optional"},
                "latest_time": {
                    "type": "string",
                    "description": "HH:MM, optional. Slots must start before this time.",
                },
                "duration_minutes": {
                    "type": "integer",
                    "description": "Only for event types that offer several lengths.",
                },
                "reschedule_booking_uid": {"type": "string"},
            },
            ["event_type_id", "start_date", "end_date"],
        ),
    },
    {
        "type": "function",
        "name": "list_bookings",
        "description": (
            "List the user's bookings. Status 'upcoming' for what's ahead, 'past' for "
            "history, 'cancelled' or 'unconfirmed' when asked. Narrow with from_date/to_date "
            "(inclusive) or attendee name/email. Each booking has a uid, which cancel and "
            "reschedule need."
        ),
        "parameters": _object(
            {
                "status": {
                    "type": "string",
                    "enum": ["upcoming", "past", "cancelled", "unconfirmed"],
                },
                "from_date": {"type": "string", "description": LOCAL_DATE},
                "to_date": {"type": "string", "description": LOCAL_DATE + ", inclusive"},
                "attendee_name": {"type": "string"},
                "attendee_email": {"type": "string"},
            },
            ["status"],
        ),
    },
    {
        "type": "function",
        "name": "create_booking",
        "description": (
            "Book a meeting with an attendee. Only call this with a start time that "
            "find_available_slots returned, plus the attendee's name and email. The user is "
            "asked to confirm before anything is booked."
        ),
        "parameters": _object(
            {
                "event_type_id": {"type": "integer"},
                "start": {"type": "string", "description": LOCAL_DATETIME},
                "attendee_name": {"type": "string"},
                "attendee_email": {"type": "string"},
                "attendee_timezone": {
                    "type": "string",
                    "description": "Attendee's IANA timezone if known; defaults to the user's.",
                },
                "duration_minutes": {
                    "type": "integer",
                    "description": "Only for event types that offer several lengths.",
                },
                "guests": {"type": "array", "items": {"type": "string"}},
                "notes": {"type": "string", "description": "Agenda or context for the meeting."},
            },
            ["event_type_id", "start", "attendee_name", "attendee_email"],
        ),
    },
    {
        "type": "function",
        "name": "cancel_booking",
        "description": (
            "Cancel a booking by uid (from list_bookings). Include the user's reason if they "
            "gave one. The user is asked to confirm first."
        ),
        "parameters": _object(
            {"booking_uid": {"type": "string"}, "reason": {"type": "string"}},
            ["booking_uid"],
        ),
    },
    {
        "type": "function",
        "name": "reschedule_booking",
        "description": (
            "Move a booking to a new start time. Check the new time first with "
            "find_available_slots, passing reschedule_booking_uid. The user is asked to "
            "confirm first."
        ),
        "parameters": _object(
            {
                "booking_uid": {"type": "string"},
                "new_start": {"type": "string", "description": LOCAL_DATETIME},
                "reason": {"type": "string"},
            },
            ["booking_uid", "new_start"],
        ),
    },
]

TOOL_NAMES = frozenset(t["name"] for t in TOOL_DEFINITIONS)