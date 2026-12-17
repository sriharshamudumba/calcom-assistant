"""Streamlit page tests: AppTest runs streamlit_app.py in-process, on a fake model and fake cal.com."""
import asyncio

import openai
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app import config
from app.background import BackgroundLoop
from tests.conftest import ok
from tests.helpers import FakeOpenAI, call, calls, say

TIMEOUT = 60  # the first run imports streamlit, openai and the app, which is slow on a Windows drive

BOOKING = {
    "uid": "b1",
    "title": "Sync",
    "start": "2030-01-17T20:00:00.000Z",
    "end": "2030-01-17T20:30:00.000Z",
    "status": "accepted",
    "attendees": [{"name": "Ana", "email": "ana@example.com"}],
}


@pytest.fixture
def page(settings, cal_account, cal_api, monkeypatch):
    """Returns (start the page, the scripted fake model). The account has one upcoming booking."""
    cal_api.get("/bookings").respond(json=ok([BOOKING]))
    fake = FakeOpenAI([])
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda: fake)
    st.cache_resource.clear()

    def start():
        return AppTest.from_file("../streamlit_app.py", default_timeout=TIMEOUT).run()

    yield start, fake
    st.cache_resource.clear()


def test_background_loop_runs_coroutines():
    async def double(x):
        await asyncio.sleep(0)
        return x * 2

    assert BackgroundLoop().run(double(21)) == 42


def test_greeting_names_the_next_meeting(page):
    start, fake = page
    at = start()
    first = at.chat_message[0].markdown[0].value
    assert first.startswith("Hi Sri. You have one meeting coming up. Next is **Sync** with Ana, ")
    assert "Times are in America/New_York." in first and not fake.requests  # no model call


def test_greeting_when_nothing_is_booked(page, cal_api):
    start, _ = page
    cal_api.get("/bookings").respond(json=ok([]))  # replaces the fixture's route
    at = start()
    assert at.chat_message[0].markdown[0].value.startswith("Hi Sri. Nothing is booked yet.")


def test_chat_shows_the_reply(page):
    start, fake = page
    fake._responses += [say("Hi! How can I help?")]
    at = start()
    at.chat_input[0].set_value("hello").run()
    assert [m.markdown[-1].value for m in at.chat_message[1:]] == ["hello", "Hi! How can I help?"]


def test_conversation_is_kept_between_messages(page):
    start, fake = page
    fake._responses += [say("one"), say("two")]
    at = start()
    at.chat_input[0].set_value("a").run()
    at.chat_input[0].set_value("b").run()
    assert len(fake.requests[1]["input"]) > len(fake.requests[0]["input"])


def test_confirm_button_runs_the_held_change(page, cal_api):
    start, fake = page
    cancel = cal_api.post("/bookings/b1/cancel").respond(json=ok(BOOKING))
    fake._responses += [
        calls(call("r1", "list_bookings", status="upcoming")),
        calls(call("c1", "cancel_booking", booking_uid="b1")),
        say("Cancelled."),
    ]
    at = start()
    at.chat_input[0].set_value("cancel my sync").run()
    assert "Please confirm" in at.chat_message[-1].markdown[-1].value and cancel.call_count == 0
    at.button(key=f"yes-{at.session_state.agent.pending.id}").click().run()
    assert cancel.call_count == 1 and at.chat_message[-1].markdown[-1].value == "Cancelled."
    assert not [b for b in at.button if b.label == "Confirm"]


def test_cancel_button_changes_nothing(page, cal_api):
    start, fake = page
    cancel = cal_api.post("/bookings/b1/cancel").respond(json=ok(BOOKING))
    fake._responses += [
        calls(call("r1", "list_bookings", status="upcoming")),
        calls(call("c1", "cancel_booking", booking_uid="b1")),
        say("OK, I left it."),
    ]
    at = start()
    at.chat_input[0].set_value("cancel my sync").run()
    at.button(key=f"no-{at.session_state.agent.pending.id}").click().run()
    assert cancel.call_count == 0 and at.chat_message[-1].markdown[-1].value == "OK, I left it."


def test_missing_config_shows_an_error(monkeypatch):
    def broken():
        raise config.ConfigError("CAL_API_KEY is not set")

    monkeypatch.setattr(config, "get_settings", broken)
    st.cache_resource.clear()
    at = AppTest.from_file("../streamlit_app.py", default_timeout=TIMEOUT).run()
    assert "CAL_API_KEY is not set" in at.error[0].value
