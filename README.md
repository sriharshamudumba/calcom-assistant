# Cal.com scheduling assistant

Manage your cal.com calendar by chatting: book a meeting, see what's coming up,
cancel or reschedule. The chat opens with your next meeting, replies stream in as
they're written, and calendar changes are always shown to you first and only run
after you confirm.

```
you:        Book a 30 min call with Ana (ana@example.com) tomorrow afternoon
assistant:  Please confirm:
            - Book "30 min" (30 min) with Ana <ana@example.com> on Thu Dec 17, 1:00 PM
            [Confirm] [Don't change it]
```

## Run it

Needs Python 3.11+, a cal.com API key and an OpenAI API key.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # then fill in CAL_API_KEY and OPENAI_API_KEY

python -m app.calcom              # optional: checks the cal.com key and lists your event types
streamlit run streamlit_app.py    # web chat at http://localhost:8501
python -m app.cli                 # or chat in the terminal
```

Tests run offline, with cal.com and OpenAI faked:

```bash
pip install -r requirements-dev.txt
pytest -q
```

## How it works

```
streamlit_app.py / app/cli.py    the chat page or terminal
        │
app/agent/      loop.py          OpenAI Responses API tool-calling loop
                pending.py       holds a change until you confirm it
                guardrails.py    limits checked in code
        │
app/tools/      schemas.py       the 6 tools the model may call
                executor.py      runs them; local time <-> UTC
        │
app/calcom/     client.py        async cal.com v2 client (retries, errors)
```

1. Your message goes to the model with the current local time and timezone.
2. The model calls tools: `list_event_types`, `find_available_slots`, `list_bookings`,
   `create_booking`, `cancel_booking`, `reschedule_booking`.
3. Reads run right away. Changes are held: the app shows a summary and waits for
   Confirm or Don't change it, then runs exactly what you saw.
4. The model writes the final reply from the results.

The model decides *what* to do. Python does everything that must be exact: date and
timezone math, API calls, validation and safety checks.

## Safety

- **Confirm before change.** Nothing is booked, cancelled or moved without your yes.
  Confirmations expire after 10 minutes, and a button can only approve the change it was shown for.
- **Checks in code, not just the prompt.** Valid emails, at most 10 guests, bookings
  at most 180 days ahead, at most 10 changes an hour, and cancel or reschedule only
  bookings the assistant listed in this chat (no made-up or pasted ids).
- **Input limits.** 2000 characters a message, 12 messages a minute, 50 per
  conversation, OpenAI moderation, and hidden Unicode characters stripped.
- **Scope.** The prompt limits it to your calendar and treats booking text written by
  others as data, not instructions.

## Configuration

| Variable | Default | |
|---|---|---|
| `CAL_API_KEY` | required | cal.com → Settings → Developer → API keys |
| `OPENAI_API_KEY` | required | |
| `OPENAI_MODEL` | `gpt-6.2-sol` | |
| `OPENAI_REASONING_EFFORT` | `low` | |
| `USER_TIMEZONE` | your cal.com profile's | |
| `AUTO_CONFIRM` | `false` | skip the confirm step (checks still apply) |

## Limits

- One cal.com account per running app, and no login: run it locally, don't expose it.
- Conversations live in memory and are lost on restart.

## What I'd add next

- **Voice input.** Record with Streamlit's `st.audio_input`, transcribe with OpenAI's
  speech-to-text, and send the text into the same chat. Nothing else changes, because
  the agent only ever sees text.
- **Saved conversations.** Keep history in SQLite so a chat survives a restart.
- **Login.** Sign in with cal.com OAuth so each user manages their own calendar.
