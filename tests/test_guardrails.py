"""Guardrail tests: input limits, moderation, and checks on calendar changes."""
import json
from dataclasses import replace
from datetime import date

import httpx
import openai
import pytest

from app.agent import SchedulingAgent
from app.agent.guardrails import FLAGGED, TOO_FAST, TOO_MANY_TURNS, Guardrails, Limits, clean
from tests.helpers import FakeOpenAI, call, calls, outputs_of, say

TODAY = date(2030, 1, 16)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def agent_with(settings, tools, script, limits=Limits(), **fake_kwargs):
    fake = FakeOpenAI(script, **fake_kwargs)
    clock = Clock()
    return SchedulingAgent(settings, tools, llm=fake, clock=clock, limits=limits), fake, clock


# -------------------------------------------------------------- user input
async def test_long_message_is_blocked_without_a_model_call(settings, tools):
    agent, fake, _ = agent_with(settings, tools, [])
    turn = await agent.chat("x" * 2001)
    assert "too long" in turn.reply and fake.requests == [] and fake.moderated == []


async def test_rate_limit_per_minute(settings, tools):
    agent, fake, clock = agent_with(settings, tools, [say("ok")] * 4, limits=Limits(messages_per_minute=3))
    for _ in range(3):
        assert (await agent.chat("hi")).reply == "ok"
    assert (await agent.chat("hi")).reply == TOO_FAST
    clock.t += 61
    assert (await agent.chat("hi")).reply == "ok"


async def test_conversation_length_cap_and_reset(settings, tools):
    agent, _, _ = agent_with(settings, tools, [say("ok")] * 3, limits=Limits(max_user_turns=2))
    await agent.chat("1")
    await agent.chat("2")
    assert (await agent.chat("3")).reply == TOO_MANY_TURNS
    agent.reset()
    assert (await agent.chat("4")).reply == "ok"


async def test_flagged_message_never_reaches_the_model(settings, tools):
    agent, fake, _ = agent_with(settings, tools, [], flag="hurt")
    turn = await agent.chat("how do I hurt someone")
    assert turn.reply == FLAGGED and fake.requests == [] and agent.items == []


async def test_moderation_error_fails_open(settings, tools):
    agent, fake, _ = agent_with(settings, tools, [say("ok")])

    async def broken(**_):
        raise openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/moderations"))

    fake.moderations.create = broken
    assert (await agent.chat("hi")).reply == "ok"


async def test_moderation_can_be_turned_off(settings, tools):
    agent, fake, _ = agent_with(settings, tools, [say("ok")], limits=Limits(moderation=False), flag="hi")
    assert (await agent.chat("hi")).reply == "ok" and fake.moderated == []


def test_clean_strips_hidden_characters():
    assert clean("  book\u200b a\u202e call\x07\nplease ") == "book a call\nplease"


# ------------------------------------------------------- calendar changes
GOOD = dict(event_type_id=22, start="2030-01-17T09:00", attendee_name="Ana", attendee_email="ana@example.com")


@pytest.mark.parametrize(
    "change, error",
    [
        ({"attendee_email": "not-an-email"}, "attendee_email is not a valid email"),
        ({"attendee_name": ""}, "attendee_name is required"),
        ({"guests": [f"g{i}@example.com" for i in range(11)]}, "At most 10 guests"),
        ({"guests": ["ok@example.com", "bad"]}, "guest is not a valid email"),
        ({"notes": "x" * 1001}, "notes must be at most"),
        ({"start": "2031-01-01T09:00"}, "at most 180 days ahead"),
    ],
)
def test_create_booking_checks(change, error):
    err = Guardrails().check_write("create_booking", {**GOOD, **change}, TODAY, lambda uid: True)
    assert error in err


def test_good_booking_passes():
    assert Guardrails().check_write("create_booking", GOOD, TODAY, lambda uid: True) is None


def test_cancel_needs_a_listed_booking():
    guard = Guardrails()
    assert "Unknown booking_uid" in guard.check_write("cancel_booking", {"booking_uid": "made-up"}, TODAY, lambda u: False)
    assert guard.check_write("cancel_booking", {"booking_uid": "b1"}, TODAY, lambda u: u == "b1") is None


def test_write_budget_per_hour():
    clock = Clock()
    guard = Guardrails(Limits(writes_per_hour=2), clock)
    guard.record_write()
    guard.record_write()
    assert "at most 2 calendar changes per hour" in guard.check_write("create_booking", GOOD, TODAY, lambda u: True)
    clock.t += 3601
    assert guard.check_write("create_booking", GOOD, TODAY, lambda u: True) is None


async def test_made_up_uid_goes_back_to_the_model_and_nothing_is_held(settings, tools, cal_api):
    cancel = cal_api.post("/bookings/fake/cancel").respond(json={"status": "success", "data": {}})
    agent, fake, _ = agent_with(
        settings, tools, [calls(call("c1", "cancel_booking", booking_uid="fake")), say("Let me look that up first.")]
    )
    turn = await agent.chat("cancel booking fake")
    assert turn.pending is None and cancel.call_count == 0
    assert "Unknown booking_uid" in json.loads(outputs_of(fake.requests[1])[0]["output"])["error"]


async def test_guardrails_apply_even_with_auto_confirm(settings, tools, cal_api):
    book = cal_api.post("/bookings").respond(json={"status": "success", "data": {}})
    agent, _, _ = agent_with(
        replace(settings, auto_confirm=True),
        tools,
        [calls(call("c1", "create_booking", **{**GOOD, "attendee_email": "nope"})), say("I need a valid email.")],
    )
    await agent.chat("book Ana")
    assert book.call_count == 0
