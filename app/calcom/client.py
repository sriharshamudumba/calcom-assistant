"""Async client for the cal.com v2 API. Returns the `data` part of each response."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

import httpx

from ..config import Settings
from .errors import CalComError

log = logging.getLogger(__name__)

# cal.com versions each group of endpoints with a `cal-api-version` header.
VERSION_BOOKINGS = "2026-02-25"
VERSION_BOOKINGS_LIST = "2026-05-01"
VERSION_SLOTS = "2024-09-04"
VERSION_EVENT_TYPES = "2026-06-12"

RETRY_STATUSES = {429, 502, 503, 504}
MAX_RETRY_AFTER = 10.0


class CalComClient:
    def __init__(
        self,
        settings: Settings,
        *,
        http: httpx.AsyncClient | None = None,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        if not settings.cal_api_key:
            raise CalComError("CAL_API_KEY is not set. Add it to your .env file.")
        self._base = settings.cal_api_base
        self._auth = {"Authorization": f"Bearer {settings.cal_api_key}"}
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=5.0))
        self._max_retries = max_retries
        self._backoff = backoff_seconds
        self._sleep = sleep

    async def __aenter__(self) -> CalComClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        version: str | None = None,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> Any:
        headers = {**self._auth, **({"cal-api-version": version} if version else {})}
        params = {k: v for k, v in (params or {}).items() if v is not None} or None
        # Only GETs are retried: retrying a POST whose response got lost could book twice.
        retries = self._max_retries if method == "GET" else 0

        for attempt in range(retries + 1):
            retry_after = None
            try:
                resp = await self._http.request(method, self._base + path, headers=headers, params=params, json=json)
            except httpx.TimeoutException:
                error = CalComError("cal.com did not answer in time")
            except httpx.TransportError as exc:
                error = CalComError(f"Could not reach cal.com: {exc}")
            else:
                body = _json(resp)
                if resp.status_code < 400 and body.get("status") != "error":
                    return body.get("data", body)
                error = CalComError.from_response(resp.status_code, body)
                if resp.status_code not in RETRY_STATUSES:
                    raise error
                retry_after = resp.headers.get("Retry-After")

            if attempt < retries:
                delay = self._delay(attempt, retry_after)
                log.warning("cal.com %s %s failed (%s); retrying in %.1fs", method, path, error, delay)
                await self._sleep(delay)
        raise error

    def _delay(self, attempt: int, retry_after: str | None) -> float:
        """The server's Retry-After (capped), else exponential backoff: 0.5s, 1s, 2s..."""
        try:
            return min(float(retry_after), MAX_RETRY_AFTER)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return self._backoff * 2**attempt

    async def get_me(self) -> dict[str, Any]:
        return await self._request("GET", "/me") or {}

    async def list_event_types(self, username: str | None = None) -> list[dict[str, Any]]:
        params = {"username": username}
        return await self._request("GET", "/event-types", version=VERSION_EVENT_TYPES, params=params) or []

    async def get_slots(
        self,
        *,
        event_type_id: int,
        start_utc: str,
        end_utc: str,
        time_zone: str,
        duration_minutes: int | None = None,
        booking_uid_to_reschedule: str | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Open start times by date: {"2026-12-17": [{"start": "..."}, ...]}."""
        params = {
            "eventTypeId": event_type_id,
            "start": start_utc,
            "end": end_utc,
            "timeZone": time_zone,
            "duration": duration_minutes,
            "bookingUidToReschedule": booking_uid_to_reschedule,
        }
        return await self._request("GET", "/slots", version=VERSION_SLOTS, params=params) or {}

    async def list_bookings(
        self,
        *,
        status: str | None = None,
        after_start_utc: str | None = None,
        before_end_utc: str | None = None,
        attendee_email: str | None = None,
        attendee_name: str | None = None,
        limit: int = 50,
        sort_start: str = "asc",
    ) -> list[dict[str, Any]]:
        params = {
            "status": status,
            "afterStart": after_start_utc,
            "beforeEnd": before_end_utc,
            "attendeeEmail": attendee_email,
            "attendeeName": attendee_name,
            "limit": limit,
            "sortStart": sort_start,
        }
        return await self._request("GET", "/bookings", version=VERSION_BOOKINGS_LIST, params=params) or []

    async def create_booking(self, payload: dict[str, Any]) -> Any:
        return await self._request("POST", "/bookings", version=VERSION_BOOKINGS, json=payload)

    async def cancel_booking(self, uid: str, reason: str | None = None) -> Any:
        body = {"cancellationReason": reason} if reason else {}
        return await self._request("POST", f"/bookings/{uid}/cancel", version=VERSION_BOOKINGS, json=body)

    async def reschedule_booking(
        self, uid: str, new_start_utc: str, *, reason: str | None = None, rescheduled_by: str | None = None
    ) -> Any:
        body: dict[str, Any] = {"start": new_start_utc}
        if reason:
            body["reschedulingReason"] = reason
        if rescheduled_by:
            body["rescheduledBy"] = rescheduled_by
        return await self._request("POST", f"/bookings/{uid}/reschedule", version=VERSION_BOOKINGS, json=body)


def _json(resp: httpx.Response) -> dict[str, Any]:
    try:
        body = resp.json()
    except ValueError:  # e.g. an HTML error page from a proxy
        return {"raw": resp.text[:500]}
    return body if isinstance(body, dict) else {"data": body}