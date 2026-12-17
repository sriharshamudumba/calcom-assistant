"""Shared test fixtures."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
import respx

from app.calcom import CalComClient
from app.config import Settings
from app.tools import CalendarTools

CAL_BASE = "https://api.cal.com/v2"


@pytest.fixture
def settings() -> Settings:
    """Valid settings for tests; never reads the real environment or .env."""
    return Settings(cal_api_key="cal_test_key", cal_api_base=CAL_BASE)


@pytest.fixture
def cal_api():
    """A fake cal.com: every httpx request to CAL_BASE is intercepted, none leave the machine.

    Tests add the routes they need, e.g. `cal_api.get("/me").respond(json={...})`.
    """
    with respx.mock(base_url=CAL_BASE, assert_all_called=False) as router:
        yield router


# ------------------------------------------------- shared by tool and agent tests
NOW = datetime(2030, 1, 16, 12, 0, tzinfo=timezone.utc)  # Wed 7 AM in New York


def ok(data):
    """cal.com's success envelope."""
    return {"status": "success", "data": data}


@pytest.fixture
def cal_account(cal_api):
    """A fake cal.com account: profile in New York, two event types. Returns the /me route."""
    me = cal_api.get("/me").respond(
        json=ok({"username": "sri", "name": "Sri", "email": "sri@example.com", "timeZone": "America/New_York"})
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
    """Real CalendarTools on a real CalComClient, talking to the fake account, frozen clock."""
    async with CalComClient(settings) as cal:
        yield CalendarTools(cal, clock=lambda: NOW)