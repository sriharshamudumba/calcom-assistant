"""The web chat: `streamlit run streamlit_app.py`."""
import itertools
import queue

import openai
import streamlit as st

from app.agent import SchedulingAgent, TurnResult
from app.background import BackgroundLoop
from app.calcom import CalComClient, CalComError
from app.config import ConfigError, get_settings
from app.tools import CalendarTools

st.set_page_config(page_title="Cal.com assistant")


@st.cache_resource
def backend():
    """Shared by every browser tab: settings, the event loop and the API clients."""
    settings = get_settings()
    return settings, BackgroundLoop(), CalComClient(settings), openai.AsyncOpenAI()


try:
    settings, bg, cal, llm = backend()
except ConfigError as exc:
    st.error(f"Config problem: {exc}")
    st.stop()


async def greeting(tools: CalendarTools) -> str:
    """The first message: what's coming up, read straight from cal.com (no model call)."""
    help_line = "I can book, check, cancel or move meetings. Just tell me what you need."
    try:
        name = ((await tools.profile()).get("name") or "").split(" ")[0]
        listed = (await tools.run("list_bookings", {"status": "upcoming"})).content
    except CalComError:
        return help_line
    hi = f"Hi {name}." if name else "Hi."
    bookings = listed.get("bookings") or []
    if not bookings:
        return f"{hi} Nothing is booked yet.\n\n{help_line}"
    first = bookings[0]
    who = ", ".join(a["name"] or a["email"] for a in first["attendees"])
    with_who = f" with {who}" if who else ""
    count = "one meeting" if len(bookings) == 1 else f"{len(bookings)} meetings"
    return (
        f"{hi} You have {count} coming up. Next is **{first['title']}**{with_who}, {first['when']}.\n\n"
        f"{help_line} Times are in {listed['timezone']}."
    )


# One conversation per browser tab. Each has its own tools, which remember the bookings it listed.
if "agent" not in st.session_state:
    tools = CalendarTools(cal, timezone_override=settings.user_timezone)
    st.session_state.agent = SchedulingAgent(settings, tools, llm=llm)
    st.session_state.messages = [{"role": "assistant", "text": bg.run(greeting(tools))}]
agent: SchedulingAgent = st.session_state.agent
messages: list[dict] = st.session_state.messages


def send(user_text: str, start) -> None:
    """start(on_text) returns the agent coroutine. Its reply streams into the page as it arrives."""
    messages.append({"role": "user", "text": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    chunks: queue.SimpleQueue[str] = queue.SimpleQueue()
    future = bg.submit(start(chunks.put))  # runs on the background loop; text arrives in chunks

    def stream():
        while not (future.done() and chunks.empty()):
            try:
                yield chunks.get(timeout=0.05)
            except queue.Empty:
                pass

    pieces = stream()
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):  # shown until the first words arrive
            first = next(pieces, "")
        st.write_stream(itertools.chain([first], pieces))
    try:
        turn: TurnResult = future.result()
        messages.append({"role": "assistant", "text": turn.reply, "note": " · ".join(turn.activity)})
    except CalComError as exc:
        messages.append({"role": "assistant", "text": f"I couldn't reach cal.com: {exc}"})
    st.rerun()


st.title("Cal.com assistant")

for m in messages:
    with st.chat_message(m["role"]):
        if m.get("note"):
            st.caption(m["note"])
        st.markdown(m["text"])

if agent.pending:
    action_id = agent.pending.id
    yes, no = st.columns(2)
    if yes.button("Confirm", key=f"yes-{action_id}", type="primary", width="stretch"):
        send("Confirm", lambda on_text: agent.confirm(action_id, True, on_text))
    if no.button("Don't change it", key=f"no-{action_id}", width="stretch"):
        send("Don't change it", lambda on_text: agent.confirm(action_id, False, on_text))

if text := st.chat_input("e.g. Book a 30 min call tomorrow at 2pm with ana@example.com"):
    send(text, lambda on_text: agent.chat(text, on_text))
