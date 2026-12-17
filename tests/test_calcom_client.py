import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from app.calcom import CalComClient, CalComError
from app.calcom import client as c
from tests.conftest import ok


class FakeSleep:
    """Records backoff delays instead of actually waiting, so tests stay fast."""

    def __init__(self):
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


@pytest.fixture
def sleep():
    return FakeSleep()


@pytest.fixture
async def cal(settings, sleep):
    async with CalComClient(settings, sleep=sleep) as client:
        yield client


# ------------------------------------------------------------ requests we send
async def test_get_me_sends_auth_and_unwraps_data(cal, cal_api):
    route = cal_api.get("/me").respond(json=ok({"name": "Fay", "timeZone": "America/New_York"}))
    me = await cal.get_me()
    assert me == {"name": "Fay", "timeZone": "America/New_York"}  # envelope removed
    req = route.calls.last.request
    assert req.headers["Authorization"] == "Bearer cal_test_key"
    assert "cal-api-version" not in req.headers  # /me is not versioned


async def test_list_bookings_params_and_version(cal, cal_api):
    route = cal_api.get("/bookings").respond(json=ok([]))
    await cal.list_bookings(status="upcoming", after_start_utc="2030-01-17T08:00:00.000Z")
    req = route.calls.last.request
    assert req.headers["cal-api-version"] == c.VERSION_BOOKINGS_LIST
    assert req.url.params["status"] == "upcoming"
    assert req.url.params["afterStart"] == "2030-01-17T08:00:00.000Z"
    assert "beforeEnd" not in req.url.params  # None values are not sent
    assert "attendeeEmail" not in req.url.params


async def test_get_slots_params(cal, cal_api):
    route = cal_api.get("/slots").respond(json=ok({"2030-01-17": [{"start": "2030-01-17T21:00:00.000Z"}]}))
    slots = await cal.get_slots(
        event_type_id=22,
        start_utc="2030-01-17T08:00:00.000Z",
        end_utc="2030-01-18T08:00:00.000Z",
        time_zone="America/Los_Angeles",
    )
    assert slots == {"2030-01-17": [{"start": "2030-01-17T21:00:00.000Z"}]}
    params = route.calls.last.request.url.params
    assert params["eventTypeId"] == "22" and params["timeZone"] == "America/Los_Angeles"
    assert route.calls.last.request.headers["cal-api-version"] == c.VERSION_SLOTS


async def test_create_booking_posts_payload(cal, cal_api):
    route = cal_api.post("/bookings").respond(201, json=ok({"uid": "abc"}))
    payload = {"start": "2030-01-17T21:00:00.000Z", "eventTypeId": 22, "attendee": {"name": "A"}}
    assert await cal.create_booking(payload) == {"uid": "abc"}
    req = route.calls.last.request
    assert json.loads(req.content) == payload
    assert req.headers["cal-api-version"] == c.VERSION_BOOKINGS


async def test_cancel_and_reschedule_bodies(cal, cal_api):
    cancel = cal_api.post("/bookings/b1/cancel").respond(json=ok({}))
    resched = cal_api.post("/bookings/b1/reschedule").respond(json=ok({}))
    await cal.cancel_booking("b1", reason="conflict")
    await cal.reschedule_booking("b1", "2030-01-18T00:00:00.000Z", rescheduled_by="fay@x.com")
    assert json.loads(cancel.calls.last.request.content) == {"cancellationReason": "conflict"}
    assert json.loads(resched.calls.last.request.content) == {
        "start": "2030-01-18T00:00:00.000Z",
        "rescheduledBy": "fay@x.com",
    }


# ------------------------------------------------------------------ errors
async def test_error_message_is_readable(cal, cal_api):
    cal_api.post("/bookings").respond(
        400, json={"status": "error", "error": {"message": "User either already has booking at this time or is not available"}}
    )
    with pytest.raises(CalComError) as exc:
        await cal.create_booking({})
    assert str(exc.value) == (
        "cal.com error 400: User either already has booking at this time or is not available"
    )
    assert exc.value.status_code == 400


@pytest.mark.parametrize(
    "status, hint",
    [(401, "API key was rejected"), (404, "could not find"), (409, "conflicts"), (503, "request failed")],
)
async def test_status_codes_get_readable_hints(cal, cal_api, status, hint):
    cal_api.post("/bookings/x/cancel").respond(status, json={"status": "error"})
    with pytest.raises(CalComError, match=hint) as exc:
        await cal.cancel_booking("x")
    assert exc.value.status_code == status


async def test_error_in_body_with_200_is_still_an_error(cal, cal_api):
    cal_api.get("/me").respond(200, json={"status": "error", "message": "weird"})
    with pytest.raises(CalComError, match="weird"):
        await cal.get_me()


async def test_non_json_error_page(cal, cal_api):
    cal_api.get("/me").respond(400, text="<html>Bad gateway</html>")
    with pytest.raises(CalComError, match="400"):
        await cal.get_me()


def test_missing_key_fails_fast(settings):
    with pytest.raises(CalComError, match="CAL_API_KEY"):
        CalComClient(replace(settings, cal_api_key=""))


# ----------------------------------------------------------------- retries
async def test_get_is_retried_on_503_then_succeeds(cal, cal_api, sleep):
    route = cal_api.get("/me")
    route.side_effect = [
        httpx.Response(503, json={"status": "error"}),
        httpx.Response(503, json={"status": "error"}),
        httpx.Response(200, json=ok({"name": "Fay"})),
    ]
    assert (await cal.get_me())["name"] == "Fay"
    assert route.call_count == 3
    assert sleep.calls == [0.5, 1.0]  # exponential backoff


async def test_get_gives_up_after_max_retries(cal, cal_api, sleep):
    route = cal_api.get("/me").respond(503, json={"status": "error"})
    with pytest.raises(CalComError):
        await cal.get_me()
    assert route.call_count == 3  # 1 try + 2 retries
    assert len(sleep.calls) == 2


async def test_retry_after_header_is_respected_and_capped(cal, cal_api, sleep):
    route = cal_api.get("/me")
    route.side_effect = [
        httpx.Response(429, headers={"Retry-After": "60"}, json={"status": "error"}),
        httpx.Response(200, json=ok({})),
    ]
    await cal.get_me()
    assert sleep.calls == [10.0]  # server asked for 60s, capped at 10s


async def test_network_error_on_get_is_retried(cal, cal_api, sleep):
    route = cal_api.get("/me")
    route.side_effect = [httpx.ConnectError("boom"), httpx.Response(200, json=ok({"name": "Fay"}))]
    assert (await cal.get_me())["name"] == "Fay"


async def test_timeout_becomes_unavailable_error(cal, cal_api):
    cal_api.get("/me").mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(CalComError, match="did not answer in time"):
        await cal.get_me()


async def test_post_is_never_retried(cal, cal_api, sleep):
    route = cal_api.post("/bookings").respond(503, json={"status": "error"})
    with pytest.raises(CalComError):
        await cal.create_booking({})
    assert route.call_count == 1  # retrying could double-book
    assert sleep.calls == []


async def test_400_is_not_retried(cal, cal_api, sleep):
    route = cal_api.get("/me").respond(400, json={"status": "error"})
    with pytest.raises(CalComError):
        await cal.get_me()
    assert route.call_count == 1


# ------------------------------------------------------------- concurrency
async def test_independent_calls_run_concurrently(cal, cal_api):
    """With async, two 0.2s calls take ~0.2s together, not 0.4s."""

    async def slow(request, data):
        await asyncio.sleep(0.2)
        return httpx.Response(200, json=ok(data))

    cal_api.get("/event-types").mock(side_effect=lambda r: slow(r, []))
    cal_api.get("/bookings").mock(side_effect=lambda r: slow(r, []))
    loop = asyncio.get_running_loop()
    start = loop.time()
    await asyncio.gather(cal.list_event_types("fay"), cal.list_bookings(status="upcoming"))
    assert loop.time() - start < 0.35


async def test_closes_only_its_own_http_client(settings):
    shared = httpx.AsyncClient()
    async with CalComClient(settings, http=shared):
        pass
    assert not shared.is_closed  # injected client belongs to the caller
    await shared.aclose()