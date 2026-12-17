"""The web chat: `streamlit run streamlit_app.py`."""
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

# One conversation per browser tab. Each has its own tools, which remember the bookings it listed.
if "agent" not in st.session_state:
    tools = CalendarTools(cal, timezone_override=settings.user_timezone)
    st.session_state.agent = SchedulingAgent(settings, tools, llm=llm)
    st.session_state.messages = []
agent: SchedulingAgent = st.session_state.agent
messages: list[dict] = st.session_state.messages


def send(user_text: str, call) -> None:
    messages.append({"role": "user", "text": user_text})
    try:
        turn: TurnResult = bg.run(call)
        messages.append({"role": "assistant", "text": turn.reply, "note": " · ".join(turn.activity)})
    except CalComError as exc:
        messages.append({"role": "assistant", "text": f"I couldn't reach cal.com: {exc}"})
    st.rerun()


st.title("Cal.com assistant")
st.caption("Book, list, cancel or reschedule meetings.")
if st.sidebar.button("Start over"):
    agent.reset()
    messages.clear()

for m in messages:
    with st.chat_message(m["role"]):
        if m.get("note"):
            st.caption(m["note"])
        st.markdown(m["text"])

if agent.pending:
    action_id = agent.pending.id
    yes, no = st.columns(2)
    if yes.button("Confirm", key=f"yes-{action_id}", type="primary", width="stretch"):
        send("Confirm", agent.confirm(action_id, True))
    if no.button("Cancel", key=f"no-{action_id}", width="stretch"):
        send("Cancel", agent.confirm(action_id, False))

if text := st.chat_input("e.g. Book a 30 min call tomorrow at 2pm with ana@example.com"):
    send(text, agent.chat(text))
