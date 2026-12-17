"""Chat in the terminal: `python -m app.cli`."""
from __future__ import annotations

import asyncio

from .agent import SchedulingAgent
from .calcom import CalComClient, CalComError
from .config import ConfigError, get_settings
from .tools import CalendarTools


async def main() -> None:
    try:
        settings = get_settings()
    except ConfigError as exc:
        raise SystemExit(f"Config problem: {exc}")

    async with CalComClient(settings) as cal:
        tools = CalendarTools(cal, timezone_override=settings.user_timezone)
        try:
            me = await tools.profile()
        except CalComError as exc:
            raise SystemExit(f"Could not connect to cal.com: {exc}")
        agent = SchedulingAgent(settings, tools)
        print(f"Hi {me.get('name') or 'there'}! Timezone: {await tools.timezone()}. /reset starts over, Ctrl-C quits.\n")

        while True:
            prompt = "yes/no › " if agent.pending else "you › "
            try:
                text = (await asyncio.to_thread(input, prompt)).strip()  # input() blocks, so use a thread
            except (EOFError, KeyboardInterrupt):
                return
            if text == "/reset":
                agent.reset()
                print("(conversation cleared)\n")
            elif text:
                turn = await agent.chat(text)
                if turn.activity:
                    print("  · " + " · ".join(turn.activity))
                print(f"\nassistant › {turn.reply}\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass