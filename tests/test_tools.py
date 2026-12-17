"""Tool layer tests: real CalendarTools + real CalComClient, with cal.com mocked by respx."""
import asyncio
import json
from datetime import datetime, timezone

import httpx
import pytest

from app.calcom import CalComClient
from app.tools import TOOL_DEFINITIONS, WRITE_TOOLS, CalendarTools

# Frozen "now": Wed 2030-01-16 12:00 UTC (7 AM in New York). 2030-01-17 is a Thursday.
NOW = datetime(2030, 1, 16, 12, 0, tzinfo=timezone.utc)


def ok(data):
    return {"status": "success", "data": data}


@pytest.fixture
def cal_account(cal_api):
    """A fake cal.com account: profile in New York, two event types."""
    me = cal_api.get("/me").respond(
        json=ok({"username": "sri", "email": "sri@example.com", "timeZone": "America/New_York"})
    )
    cal_api.get("/event-types").respond(
        json=ok(
            [
                {"id": 11, "title": "15 min meeting", "lengthInMinutes": 15},
                {"id": 22, "title": "30 min meeting", "lengthInMinutes": 30},
            ]
        )
    )
    return me


@pytest.fixture
async def tools(settings, cal_account):
    async with CalComClient(settings) as cal:
        yield CalendarTools(cal, clock=lambda: NOW)


# ---------------------------------------------------------------- schemas
def test_tool_definitions_are_well_formed():
    names = {t["name"] for t in TOOL_DEFINITIONS}
    assert WRITE_TOOLS <= names
    for t in TOOL_DEFINITIONS:
        assert t["type"] == "function"
        schema = t["parameters"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert set(schema["required"]) <= set(schema["properties"])
        assert len(t["description"]) > 40  # Claude relies on these, so they must say something


# ------------------------------------------------------------ user context
async def test_timezone_from_profile_and_override(tools, settings):
    assert await tools.timezone() == "America/New_York"
    async with CalComClient(settings) as cal:
        assert await CalendarTools(cal, timezone_override="Asia/Kolkata").timezone() == "Asia/Kolkata"


async def test_profile_is_fetched_once_even_when_tools_run_concurrently(tools, cal_account):
    await asyncio.gather(tools.timezone(), tools.timezone(), tools.event_types())
    assert cal_account.call_count == 1  # the lock + cache prevent duplicate /me calls


# ------------------------------------------------------------------- tools
async def test_list_event_types(tools):
    result = await tools.run("list_event_types", {})
    assert not result.is_error
    assert [(e["id"], e["length_minutes"]) for e in result.content["event_types"]] == [(11, 15), (22, 30)]


async def test_find_slots_converts_to_local_and_filters_afternoon(tools, cal_api):
    route = cal_api.get("/slots").respond(
        json=ok(
            {
                "2030-01-17": [
                    {"start": "2030-01-17T14:00:00.000Z"},  # 09:00 NY, before window
                    {"start": "2030-01-17T18:00:00.000Z"},  # 13:00 NY
                    {"start": "2030-01-17T19:30:00.000Z"},  # 14:30 NY
                    {"start": "2030-01-17T22:00:00.000Z"},  # 17:00 NY, not before latest
                ]
            }
        )
    )
    result = await tools.run(
        "find_available_slots",
        {"event_type_id": 22, "start_date": "2030-01-17", "end_date": "2030-01-17",
         "earliest_time": "12:00", "latest_time": "17:00"},
    )
    assert not result.is_error
    assert result.content["slots_by_day"] == {"2030-01-17 (Thu)": ["13:00", "14:30"]}
    params = route.calls.last.request.url.params
    assert params["start"] == "2030-01-17T05:00:00.000Z"  # NY midnight, in UTC
    assert params["end"] == "2030-01-18T05:00:00.000Z"
    assert params["timeZone"] == "America/New_York"


async def test_find_slots_today_starts_from_now(tools, cal_api):
    route = cal_api.get("/slots").respond(json=ok({}))
    result = await tools.run(
        "find_available_slots", {"event_type_id": 22, "start_date": "2030-01-16", "end_date": "2030-01-16"}
    )
    assert route.calls.last.request.url.params["start"] == "2030-01-16T12:00:00.000Z"  # not midnight
    assert result.content["note"] == "No open slots in that window."


async def test_find_slots_in_the_past_does_not_call_cal_com(tools, cal_api):
    route = cal_api.get("/slots").respond(json=ok({}))
    result = await tools.run(
        "find_available_slots", {"event_type_id": 22, "start_date": "2020-01-01", "end_date": "2020-01-02"}
    )
    assert not result.is_error and result.content["slots_by_day"] == {}
    assert route.call_count == 0


@pytest.mark.parametrize(
    "start,end,message",
    [("2030-01-20", "2030-01-17", "before start_date"), ("2030-01-01", "2030-03-01", "at most")],
)
async def test_find_slots_rejects_bad_ranges(tools, start, end, message):
    result = await tools.run("find_available_slots", {"event_type_id": 22, "start_date": start, "end_date": end})
    assert result.is_error and message in result.content["error"]


async def test_list_bookings_for_a_day(tools, cal_api):
    route = cal_api.get("/bookings").respond(
        json=ok(
            [
                {
                    "uid": "b1",
                    "title": "Intro with Sam",
                    "status": "accepted",
                    "start": "2030-01-17T16:00:00.000Z",
                    "end": "2030-01-17T16:30:00.000Z",
                    "duration": 30,
                    "attendees": [{"name": "Sam", "email": "sam@example.com", "timeZone": "x"}],
                }
            ]
        )
    )
    result = await tools.run("list_bookings", {"status": "upcoming", "from_date": "2030-01-17", "to_date": "2030-01-17"})
    b = result.content["bookings"][0]
    assert b["when"] == "Thu Jan 17, 11:00 AM"
    assert b["start_local"] == "2030-01-17T11:00-05:00"
    assert b["attendees"] == [{"name": "Sam", "email": "sam@example.com"}]  # trimmed
    params = route.calls.last.request.url.params
    assert params["afterStart"] == "2030-01-17T05:00:00.000Z"
    assert params["beforeEnd"] == "2030-01-18T05:00:00.000Z"
    assert params["sortStart"] == "asc"


async def test_create_booking_builds_utc_payload(tools, cal_api):
    route = cal_api.post("/bookings").respond(
        201, json=ok({"uid": "n1", "title": "30 min meeting", "start": "2030-01-17T19:00:00.000Z"})
    )
    result = await tools.run(
        "create_booking",
        {"event_type_id": 22, "start": "2030-01-17T14:00", "attendee_name": "Alex",
         "attendee_email": "alex@example.com", "notes": "Backend role"},
    )
    assert not result.is_error and result.content["booked"]
    assert result.content["booking"]["when"] == "Thu Jan 17, 2:00 PM"
    assert json.loads(route.calls.last.request.content) == {
        "start": "2030-01-17T19:00:00.000Z",
        "eventTypeId": 22,
        "attendee": {"name": "Alex", "email": "alex@example.com",
                     "timeZone": "America/New_York", "language": "en"},
        "bookingFieldsResponses": {"notes": "Backend role"},
    }


async def test_create_booking_in_the_past_is_refused_without_calling_cal_com(tools, cal_api):
    route = cal_api.post("/bookings").respond(201, json=ok({}))
    result = await tools.run(
        "create_booking",
        {"event_type_id": 22, "start": "2030-01-16T06:00", "attendee_name": "A", "attendee_email": "a@x.com"},
    )
    assert result.is_error and "past" in result.content["error"]
    assert route.call_count == 0


async def test_create_booking_rejects_unknown_attendee_timezone(tools):
    result = await tools.run(
        "create_booking",
        {"event_type_id": 22, "start": "2030-01-17T14:00", "attendee_name": "A",
         "attendee_email": "a@x.com", "attendee_timezone": "Mars/Olympus"},
    )
    assert result.is_error


async def test_reschedule_sends_utc_and_owner_email(tools, cal_api):
    route = cal_api.post("/bookings/b1/reschedule").respond(
        201, json=ok({"uid": "b2", "start": "2030-01-17T21:00:00.000Z"})
    )
    result = await tools.run("reschedule_booking", {"booking_uid": "b1", "new_start": "2030-01-17T16:00"})
    assert result.content["rescheduled"]
    assert json.loads(route.calls.last.request.content) == {
        "start": "2030-01-17T21:00:00.000Z",
        "rescheduledBy": "sri@example.com",
    }


# --------------------------------------------------------------- failures
async def test_cal_com_errors_become_tool_errors(tools, cal_api):
    cal_api.post("/bookings/zzz/cancel").respond(404, json={"status": "error", "error": {"message": "Booking not found"}})
    result = await tools.run("cancel_booking", {"booking_uid": "zzz"})
    assert result.is_error and "not found" in result.content["error"]
    assert json.loads(result.to_json()) == result.content


async def test_bad_arguments_and_unknown_tools_become_tool_errors(tools):
    assert (await tools.run("delete_everything", {})).is_error
    assert (await tools.run("cancel_booking", {})).is_error  # missing booking_uid
    assert (await tools.run("cancel_booking", {"booking_uid": "b", "extra": 1})).is_error
    bad_date = await tools.run("find_available_slots", {"event_type_id": 22, "start_date": "soon", "end_date": "x"})
    assert bad_date.is_error and "Invalid input" in bad_date.content["error"]


async def test_network_failure_becomes_tool_error(settings, cal_account, cal_api):
    cal_api.post("/bookings").mock(side_effect=httpx.ConnectError("down"))
    async with CalComClient(settings) as cal:
        tools = CalendarTools(cal, clock=lambda: NOW)
        result = await tools.run(
            "create_booking",
            {"event_type_id": 22, "start": "2030-01-17T14:00", "attendee_name": "A", "attendee_email": "a@x.com"},
        )
    assert result.is_error and "Could not reach cal.com" in result.content["error"]


# ------------------------------------------------------- confirm sentences
async def test_describe_actions(tools, cal_api):
    cal_api.get("/bookings").respond(
        json=ok([{"uid": "b1", "title": "Board sync", "start": "2030-01-17T20:00:00.000Z"}])
    )
    await tools.run("list_bookings", {"status": "upcoming"})
    assert await tools.describe_action("cancel_booking", {"booking_uid": "b1"}) == (
        'Cancel "Board sync" on Thu Jan 17, 3:00 PM'
    )
    assert await tools.describe_action("reschedule_booking", {"booking_uid": "b1", "new_start": "2030-01-18T09:30"}) == (
        'Move "Board sync" on Thu Jan 17, 3:00 PM to Fri Jan 18, 9:30 AM'
    )
    assert await tools.describe_action(
        "create_booking",
        {"event_type_id": 22, "start": "2030-01-17T14:00", "attendee_name": "Alex", "attendee_email": "a@x.com"},
    ) == 'Book "30 min meeting" (30 min) with Alex <a@x.com> on Thu Jan 17, 2:00 PM'
    assert await tools.describe_action("cancel_booking", {"booking_uid": "unknown"}) == "Cancel booking unknown"