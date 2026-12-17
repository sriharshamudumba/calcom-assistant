"""Live check against your cal.com account: `python -m app.calcom`."""
from __future__ import annotations

import asyncio

from ..config import ConfigError, get_settings
from .client import CalComClient
from .errors import CalComError


async def main() -> None:
    async with CalComClient(get_settings()) as cal:
        me = await cal.get_me()
        print(f"Profile: {me.get('name')} <{me.get('email')}>, timezone {me.get('timeZone')}")
        event_types, bookings = await asyncio.gather(
            cal.list_event_types(me.get("username")),
            cal.list_bookings(status="upcoming", limit=5),
        )
        print("Event types:", [(e.get("id"), e.get("title"), e.get("lengthInMinutes")) for e in event_types])
        print("Next bookings:", [(b.get("start"), b.get("title")) for b in bookings])


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (CalComError, ConfigError) as exc:
        raise SystemExit(f"cal.com problem: {exc}")