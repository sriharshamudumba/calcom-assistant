"""Agent loop tests. OpenAI is replaced by a scripted fake; cal.com by respx."""
import asyncio
import json
from dataclasses import replace

import httpx
import openai
import pytest

from app.agent import SchedulingAgent
from app.agent.loop import MAX_STEPS
from app.agent.pending import parse_yes_no
from tests.conftest import ok
from tests.helpers import FakeOpenAI, api_error, call, calls, known, message, outputs_of, say


def make_agent(settings, tools, script, **fake_kwargs):
    fake = FakeOpenAI(script, **fake_kwargs)
    return SchedulingAgent(settings, tools, llm=fake), fake


@pytest.fixture(autouse=True)
def _b1_is_known(tools):
    """Most tests cancel booking b1, as if the user had listed it first."""
    known(tools, "b1")


# --------------------------------------------------------------- happy path
async def test_read_flow_runs_tool_then_answers(settings, tools, cal_api):
    cal_api.get("/bookings").respond(json=ok([]))
    agent, fake = make_agent(
        settings,
        tools,
        [
            calls(call("c1", "list_bookings", status="upcoming", from_date="2030-01-17", to_date="2030-01-17")),
            say("Your calendar is clear tomorrow."),
        ],
    )
    turn = await agent.chat("what's on tomorrow?")
    assert turn.reply == "Your calendar is clear tomorrow."
    assert turn.activity == ["Read your calendar"]
    # Every user message starts with the context line: local time, timezone, owner.
    first = fake.requests[0]["input"][0]
    assert first["role"] == "user"
    assert first["content"][0]["text"] == (
        "<context>Now: Wednesday 2030-01-16 07:00 (America/New_York). Calendar owner: Sri <sri@example.com>.</context>"
    )
    assert first["content"][1]["text"] == "what's on tomorrow?"
    # The second request carries the model's call and our output, linked by call_id.
    second = fake.requests[1]["input"]
    assert second[1]["type"] == "function_call"
    out = outputs_of(fake.requests[1])[0]
    assert out["call_id"] == "c1" and json.loads(out["output"])["count"] == 0


async def test_request_settings(settings, tools):
    agent, fake = make_agent(settings, tools, [say("hi")])
    await agent.chat("hello")
    req = fake.requests[0]
    assert req["model"] == "gpt-6.2-sol"
    assert req["reasoning"] == {"effort": "low"}
    assert req["instructions"].startswith("You are a scheduling assistant")
    assert req["store"] is False and req["include"] == ["reasoning.encrypted_content"]
    assert {t["name"] for t in req["tools"]} >= {"list_bookings", "create_booking"}
    assert all(t["type"] == "function" for t in req["tools"])
    assert "tool_choice" not in req  # the model decides when to use tools


async def test_reasoning_items_are_sent_back(settings, tools, cal_api):
    cal_api.get("/bookings").respond(json=ok([]))
    reasoning = {"type": "reasoning", "id": "rs_1", "encrypted_content": "abc", "summary": []}
    agent, fake = make_agent(
        settings, tools, [calls(reasoning, call("c1", "list_bookings", status="upcoming")), say("Clear.")]
    )
    await agent.chat("anything today?")
    assert reasoning in fake.requests[1]["input"]  # passed back unchanged


async def test_parallel_tool_calls_run_concurrently_and_keep_order(settings, tools, cal_api):
    async def slow(request):
        await asyncio.sleep(0.2)
        return httpx.Response(200, json=ok([] if "bookings" in str(request.url) else {}))

    cal_api.get("/bookings").mock(side_effect=slow)
    cal_api.get("/slots").mock(side_effect=slow)
    agent, fake = make_agent(
        settings,
        tools,
        [
            calls(
                call("a", "list_bookings", status="upcoming"),
                call("b", "find_available_slots", event_type_id=22, start_date="2030-01-17", end_date="2030-01-17"),
            ),
            say("Here you go."),
        ],
    )
    await tools.profile()  # warm the cache so we only time the two tool calls
    loop = asyncio.get_running_loop()
    start = loop.time()
    await agent.chat("bookings and slots tomorrow")
    assert loop.time() - start < 0.35  # both 0.2s calls overlapped
    assert [o["call_id"] for o in outputs_of(fake.requests[1])] == ["a", "b"]  # same order


async def test_tool_errors_reach_the_model(settings, tools, cal_api):
    known(tools, "zzz")
    cal_api.post("/bookings/zzz/cancel").respond(404, json={"status": "error", "error": {"message": "Booking not found"}})
    agent, fake = make_agent(
        replace(settings, auto_confirm=True),
        tools,
        [calls(call("c1", "cancel_booking", booking_uid="zzz")), say("I couldn't find that booking.")],
    )
    turn = await agent.chat("cancel zzz")
    assert "not found" in json.loads(outputs_of(fake.requests[1])[0]["output"])["error"]
    assert turn.reply == "I couldn't find that booking." and not turn.calendar_changed


async def test_invalid_json_arguments_become_a_tool_error(settings, tools):
    bad = {"type": "function_call", "call_id": "c1", "name": "list_bookings", "arguments": "{not json"}
    agent, fake = make_agent(settings, tools, [calls(bad), say("Let me try again.")])
    await agent.chat("list")
    assert "not valid JSON" in json.loads(outputs_of(fake.requests[1])[0]["output"])["error"]


# ------------------------------------------------- confirm before changes
BOOK = dict(event_type_id=22, start="2030-01-17T09:00", attendee_name="Ana", attendee_email="ana@example.com")
CANCEL_B1 = 'Cancel "Sync" on Thu Jan 17, 3:00 PM'


def held_cancel_script(*after):
    return [calls(message("Cancelling it."), call("c1", "cancel_booking", booking_uid="b1")), *after]


async def test_write_is_held_until_the_user_answers(settings, tools, cal_api):
    cancel = cal_api.post("/bookings/b1/cancel").respond(json=ok({}))
    agent, fake = make_agent(settings, tools, held_cancel_script())
    turn = await agent.chat("cancel my 3pm")
    assert cancel.call_count == 0  # nothing touched the real calendar
    assert len(fake.requests) == 1  # the turn stopped to ask; the model wasn't called again
    assert turn.pending is agent.pending and turn.pending.summaries == [CANCEL_B1]
    assert turn.reply.startswith(f"Cancelling it.\n\nPlease confirm:\n- {CANCEL_B1}")
    assert not turn.calendar_changed


async def test_yes_runs_exactly_what_was_shown(settings, tools, cal_api):
    book = cal_api.post("/bookings").respond(json=ok({"uid": "new1", "start": "2030-01-17T14:00:00.000Z"}))
    agent, fake = make_agent(settings, tools, [calls(call("c1", "create_booking", **BOOK)), say("Booked!")])
    turn = await agent.chat("book Ana tomorrow 9am")
    assert turn.pending.summaries == ['Book "30 min meeting" (30 min) with Ana <ana@example.com> on Thu Jan 17, 9:00 AM']
    turn = await agent.chat("yes")
    assert book.call_count == 1
    sent = json.loads(book.calls[0].request.content)
    assert sent["start"] == "2030-01-17T14:00:00.000Z" and sent["attendee"]["email"] == "ana@example.com"
    assert turn.reply == "Booked!" and turn.calendar_changed and turn.activity == ["Booked the meeting"]
    assert agent.pending is None
    out = outputs_of(fake.requests[1])[0]
    assert out["call_id"] == "c1" and json.loads(out["output"])["booked"] is True


async def test_no_declines_and_tells_the_model(settings, tools, cal_api):
    cancel = cal_api.post("/bookings/b1/cancel").respond(json=ok({}))
    agent, fake = make_agent(settings, tools, held_cancel_script(say("OK, I left it as is.")))
    await agent.chat("cancel my 3pm")
    turn = await agent.chat("no")
    assert cancel.call_count == 0
    assert json.loads(outputs_of(fake.requests[1])[0]["output"])["message"].startswith("The user declined")
    assert turn.reply == "OK, I left it as is." and not turn.calendar_changed


async def test_a_new_message_drops_the_pending_change(settings, tools, cal_api):
    cancel = cal_api.post("/bookings/b1/cancel").respond(json=ok({}))
    agent, fake = make_agent(settings, tools, held_cancel_script(say("Sure, what time instead?")))
    await agent.chat("cancel my 3pm")
    await agent.chat("actually, move it instead")
    assert cancel.call_count == 0 and agent.pending is None
    second = fake.requests[1]["input"]
    # The held call gets its "superseded" output first, then the new user message.
    assert "new message instead of confirming" in json.loads(second[-2]["output"])["message"]
    assert second[-1]["content"][1]["text"] == "actually, move it instead"


async def test_confirm_checks_the_action_id(settings, tools, cal_api):
    cancel = cal_api.post("/bookings/b1/cancel").respond(json=ok({"uid": "b1"}))
    agent, _ = make_agent(settings, tools, held_cancel_script(say("Cancelled.")))
    turn = await agent.chat("cancel my 3pm")
    stale = await agent.confirm("not-the-id", approve=True)
    assert "nothing waiting" in stale.reply and cancel.call_count == 0
    done = await agent.confirm(turn.pending.id, approve=True)
    assert cancel.call_count == 1 and done.reply == "Cancelled."
    assert "nothing waiting" in (await agent.confirm(turn.pending.id, approve=True)).reply  # can't run twice


async def test_an_old_confirmation_expires(settings, tools, cal_api):
    cancel = cal_api.post("/bookings/b1/cancel").respond(json=ok({}))
    clock = [1000.0]
    agent = SchedulingAgent(settings, tools, llm=FakeOpenAI(held_cancel_script(say("That timed out."))), clock=lambda: clock[0])
    await agent.chat("cancel my 3pm")
    clock[0] += 11 * 60
    turn = await agent.chat("yes")
    assert cancel.call_count == 0 and turn.reply == "That timed out."


async def test_broken_write_arguments_go_back_to_the_model_not_the_user(settings, tools):
    agent, fake = make_agent(
        settings, tools, [calls(call("c1", "create_booking", event_type_id=22, attendee_name="Ana")), say("I need a time.")]
    )
    turn = await agent.chat("book Ana")
    assert turn.pending is None and turn.reply == "I need a time."
    assert "attendee_email" in json.loads(outputs_of(fake.requests[1])[0]["output"])["error"]


async def test_reads_in_the_same_step_still_run(settings, tools, cal_api):
    cal_api.get("/bookings").respond(json=ok([]))
    agent, _ = make_agent(
        settings, tools, [calls(call("r1", "list_bookings", status="upcoming"), call("c1", "cancel_booking", booking_uid="b1"))]
    )
    turn = await agent.chat("cancel my 3pm")
    assert turn.activity == ["Read your calendar"] and turn.pending is not None
    # The read got its output; the write is still open, waiting for the user.
    answered = {i["call_id"] for i in agent.items if isinstance(i, dict) and i.get("type") == "function_call_output"}
    assert answered == {"r1"}


async def test_openai_error_after_yes_still_reports_the_change(settings, tools, cal_api):
    cal_api.post("/bookings/b1/cancel").respond(json=ok({"uid": "b1"}))
    agent, _ = make_agent(settings, tools, held_cancel_script(api_error()))
    await agent.chat("cancel my 3pm")
    turn = await agent.chat("yes")
    assert turn.calendar_changed and turn.reply.startswith("Done.")
    assert agent.items[-1]["type"] == "function_call_output"  # history stays valid for the next message


@pytest.mark.parametrize(
    "text, expected",
    [("yes", True), ("Yes!", True), ("go ahead", True), ("no", False), ("Nope.", False),
     ("yes but at 3pm", None), ("move it to Friday", None), ("", None)],
)
def test_parse_yes_no(text, expected):
    assert parse_yes_no(text) is expected


async def test_auto_confirm_runs_write_tools(settings, tools, cal_api):
    cancel = cal_api.post("/bookings/b1/cancel").respond(json=ok({"uid": "b1", "status": "cancelled"}))
    agent, _ = make_agent(
        replace(settings, auto_confirm=True),
        tools,
        [calls(call("c1", "cancel_booking", booking_uid="b1")), say("Cancelled.")],
    )
    turn = await agent.chat("cancel it")
    assert cancel.call_count == 1
    assert turn.calendar_changed and turn.activity == ["Cancelled the booking"]


# ---------------------------------------------------------------- failures
async def test_api_error_rolls_back_the_turn(settings, tools):
    agent, _ = make_agent(settings, tools, [say("first"), api_error()])
    await agent.chat("hello")
    before = list(agent.items)
    turn = await agent.chat("second message")
    assert "error" in turn.reply.lower()
    assert agent.items == before  # failed turn left no half-finished history


async def test_bad_key_gives_a_clear_message(settings, tools):
    auth_error = openai.AuthenticationError(
        "bad key", response=httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com")), body=None
    )
    agent, _ = make_agent(settings, tools, [auth_error])
    turn = await agent.chat("hello")
    assert "OPENAI_API_KEY" in turn.reply and agent.items == []


async def test_refusal_is_handled(settings, tools):
    refusal = {"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "No."}]}
    agent, _ = make_agent(settings, tools, [{"output": [refusal]}])
    assert "can't help" in (await agent.chat("...")).reply


async def test_incomplete_answer_is_flagged(settings, tools):
    agent, _ = make_agent(settings, tools, [{"output": [message("Your week:")], "status": "incomplete"}])
    turn = await agent.chat("summarize my year")
    assert turn.reply.startswith("Your week:") and "cut short" in turn.reply


async def test_runaway_loop_is_capped(settings, tools, cal_api):
    cal_api.get("/bookings").respond(json=ok([]))
    script = [calls(call(f"c{i}", "list_bookings", status="upcoming")) for i in range(MAX_STEPS)]
    agent, fake = make_agent(settings, tools, script)
    turn = await agent.chat("loop forever")
    assert len(fake.requests) == MAX_STEPS
    assert "more steps than expected" in turn.reply


# ------------------------------------------------------------- concurrency
async def test_messages_in_one_conversation_are_handled_one_at_a_time(settings, tools):
    agent, _ = make_agent(settings, tools, [say("one"), say("two")], delay=0.05)
    first, second = await asyncio.gather(agent.chat("1"), agent.chat("2"))
    assert (first.reply, second.reply) == ("one", "two")
    kinds = [i.get("type", i.get("role")) for i in agent.items]
    assert kinds == ["user", "message", "user", "message"]  # never interleaved

async def test_reply_streams_as_it_is_written(settings, tools, cal_api):
    cal_api.get("/bookings").respond(json=ok([]))
    agent, _ = make_agent(
        settings, tools, [calls(call("c1", "list_bookings", status="upcoming")), say("All clear.")]
    )
    streamed = []
    turn = await agent.chat("anything on?", on_text=streamed.append)
    assert "".join(streamed).strip() == "All clear." == turn.reply


async def test_reply_streams_as_it_is_written(settings, tools, cal_api):
    cal_api.get("/bookings").respond(json=ok([]))
    agent, _ = make_agent(
        settings, tools, [calls(call("c1", "list_bookings", status="upcoming")), say("All clear.")]
    )
    streamed = []
    turn = await agent.chat("anything on?", on_text=streamed.append)
    assert "".join(streamed).strip() == "All clear." == turn.reply
