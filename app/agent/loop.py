"""The agent loop: call the model, run the tools it asks for, repeat until it answers.

Uses OpenAI's Responses API. One SchedulingAgent holds one conversation. Calendar
changes are held as a PendingAction until the user says yes (see pending.py).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import openai

from ..calcom import CalComError
from ..config import Settings
from ..tools import TOOL_DEFINITIONS, WRITE_TOOLS, CalendarTools, ToolResult
from .guardrails import FLAGGED, Guardrails, Limits, clean, is_flagged
from .pending import DECLINED, EXPIRED, SUPERSEDED, HeldCall, PendingAction, parse_yes_no
from .prompts import SYSTEM_PROMPT, context_block

log = logging.getLogger(__name__)

MAX_STEPS = 12  # model calls per user message
MAX_OUTPUT_TOKENS = 16000

ACTIVITY_LABELS = {
    "list_event_types": "Looked up your event types",
    "find_available_slots": "Checked availability",
    "list_bookings": "Read your calendar",
    "create_booking": "Booked the meeting",
    "cancel_booking": "Cancelled the booking",
    "reschedule_booking": "Rescheduled the booking",
}

BAD_KEY = "I can't reach OpenAI: the API key was rejected. Set OPENAI_API_KEY in .env and restart."


@dataclass
class TurnResult:
    reply: str = ""
    activity: list[str] = field(default_factory=list)
    calendar_changed: bool = False
    pending: PendingAction | None = None  # set when waiting for a yes/no


OnText = Callable[[str], None] | None  # receives reply text as it streams


class SchedulingAgent:
    def __init__(
        self,
        settings: Settings,
        tools: CalendarTools,
        llm: openai.AsyncOpenAI | Any | None = None,
        clock: Callable[[], float] = time.monotonic,
        limits: Limits | None = None,
    ):
        self.settings = settings
        self.tools = tools
        self.llm = llm or openai.AsyncOpenAI()
        self.items: list[Any] = []  # the conversation, as Responses API input items
        self.pending: PendingAction | None = None
        self.guard = Guardrails(limits, clock)
        self._clock = clock
        self._lock = asyncio.Lock()  # one message at a time per conversation

    async def chat(self, text: str, on_text: OnText = None) -> TurnResult:
        async with self._lock:
            text = clean(text)
            if blocked := self.guard.check_message(text):
                return TurnResult(blocked)
            if self.pending and (answer := parse_yes_no(text)) is not None:
                return await self._resolve(self.pending, answer, on_text)
            if self.guard.limits.moderation and await is_flagged(self.llm, text):
                return TurnResult(FLAGGED)
            if self.pending:
                self._close(self.pending, SUPERSEDED)  # a new request replaces the old one

            checkpoint = len(self.items)
            self.items.append(await self._user_message(text))
            try:
                return await self._run(TurnResult(), on_text)
            except openai.APIError as exc:
                # Drop the half-finished turn: an unanswered function call breaks later requests.
                del self.items[checkpoint:]
                if isinstance(exc, openai.AuthenticationError):
                    return TurnResult(BAD_KEY)
                log.warning("OpenAI API error: %r", exc)
                return TurnResult(f"I hit an error talking to OpenAI ({type(exc).__name__}). Please try again.")

    async def confirm(self, action_id: str, approve: bool, on_text: OnText = None) -> TurnResult:
        """Answer a pending change by id, so an old button can't approve a newer change."""
        async with self._lock:
            if not self.pending or self.pending.id != action_id:
                return TurnResult("There's nothing waiting for your confirmation.")
            return await self._resolve(self.pending, approve, on_text)

    def reset(self) -> None:
        self.items.clear()
        self.pending = None
        self.guard.reset()

    async def _resolve(self, action: PendingAction, approve: bool, on_text: OnText) -> TurnResult:
        turn = TurnResult()
        if action.expired(self._clock()):
            self._close(action, EXPIRED)
        elif not approve:
            self._close(action, DECLINED)
        else:
            self.pending = None
            for held in action.calls:  # in order, never concurrently: they may touch the same booking
                self._add_output(held.call_id, await self._execute_write(held.name, held.args, turn))
        try:
            return await self._run(turn, on_text)
        except openai.APIError as exc:
            # The calendar may have changed already, so keep the history and say so.
            log.warning("OpenAI API error after confirm: %r", exc)
            done = "Done" if turn.calendar_changed else "Nothing was changed"
            turn.reply = f"{done}. (I couldn't reach OpenAI to write a reply.)"
            return turn

    def _close(self, action: PendingAction, payload: dict[str, Any]) -> None:
        for held in action.calls:
            self._add_output(held.call_id, ToolResult(payload))
        self.pending = None

    def _add_output(self, call_id: str, result: ToolResult) -> None:
        self.items.append({"type": "function_call_output", "call_id": call_id, "output": result.to_json()})

    async def _run(self, turn: TurnResult, on_text: OnText = None) -> TurnResult:
        texts: list[str] = []
        for _ in range(MAX_STEPS):
            response = await self._call_model(on_text)
            output = list(_get(response, "output") or [])
            self.items.extend(output)  # sent back unchanged, reasoning included
            if _get(response, "status") == "failed":
                texts.append("OpenAI couldn't finish that answer. Please try again.")
                break

            text, refused = _message_text(output)
            if text:
                texts.append(text)
                if on_text:
                    on_text("\n\n")
            if refused:
                texts.append("Sorry, I can't help with that one.")
                break

            calls = [item for item in output if _get(item, "type") == "function_call"]
            if not calls:
                if _get(response, "status") == "incomplete":
                    texts.append("My answer was cut short. Could you ask again more narrowly?")
                break

            results = await asyncio.gather(*(self._run_call(c, turn) for c in calls))
            for c, r in zip(calls, results):
                if isinstance(r, ToolResult):
                    self._add_output(_get(c, "call_id"), r)
            held = tuple(r for r in results if isinstance(r, HeldCall))
            if held:
                self.pending = turn.pending = PendingAction(held, created_at=self._clock())
                texts.append(self.pending.prompt())
                break
        else:
            texts.append("That took more steps than expected. Could you rephrase or narrow it down?")

        turn.reply = "\n\n".join(texts) or "Done."
        return turn

    async def _run_call(self, call: Any, turn: TurnResult) -> ToolResult | HeldCall:
        """Reads run now. Writes are checked, then held for confirmation (or run, with AUTO_CONFIRM)."""
        name = _get(call, "name")
        try:
            args = json.loads(_get(call, "arguments") or "{}")
        except json.JSONDecodeError as exc:
            return ToolResult({"error": f"Arguments for {name} were not valid JSON: {exc}"}, is_error=True)
        if not isinstance(args, dict):
            return ToolResult({"error": f"Arguments for {name} must be a JSON object"}, is_error=True)

        if name not in WRITE_TOOLS:
            result = await self.tools.run(name, args)
            _note(turn, name)
            return result

        today = (await self.tools.now_local()).date()
        if err := self.guard.check_write(name, args, today, self.tools.knows_booking):
            return ToolResult({"error": err}, is_error=True)
        if self.settings.auto_confirm:
            return await self._execute_write(name, args, turn)
        try:
            summary = await self.tools.describe_action(name, args)
        except (KeyError, ValueError, TypeError, CalComError) as exc:
            return ToolResult({"error": f"Could not prepare {name}: {exc}"}, is_error=True)
        return HeldCall(_get(call, "call_id"), name, args, summary)

    async def _execute_write(self, name: str, args: dict[str, Any], turn: TurnResult) -> ToolResult:
        log.info("calendar change: %s %s", name, json.dumps(args))
        result = await self.tools.run(name, args)
        if not result.is_error:
            self.guard.record_write()
            _note(turn, name)
            turn.calendar_changed = True
        return result

    async def _call_model(self, on_text: OnText) -> Any:
        """Streams the response, passing text to on_text as it arrives; returns the final response."""
        stream = await self.llm.responses.create(
            model=self.settings.openai_model,
            instructions=SYSTEM_PROMPT,
            input=self.items,
            tools=TOOL_DEFINITIONS,
            reasoning={"effort": self.settings.reasoning_effort},
            max_output_tokens=MAX_OUTPUT_TOKENS,
            # We keep the history ourselves, so OpenAI doesn't need to store it. Reasoning
            # then comes back encrypted, and we pass it back as-is.
            store=False,
            include=["reasoning.encrypted_content"],
            stream=True,
        )
        final = None
        async for event in stream:
            if event.type == "response.output_text.delta" and on_text:
                on_text(event.delta)
            elif event.type in ("response.completed", "response.incomplete", "response.failed"):
                final = event.response
        return final

    async def _user_message(self, text: str) -> dict[str, Any]:
        me = await self.tools.profile()
        context = context_block(await self.tools.now_local(), await self.tools.timezone(), me.get("name"), me.get("email"))
        return {"role": "user", "content": [{"type": "input_text", "text": context}, {"type": "input_text", "text": text}]}


def _get(item: Any, key: str, default: Any = None) -> Any:
    """Output items are SDK objects, but the ones we build (and tests use) are dicts."""
    return item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)


def _message_text(output: list[Any]) -> tuple[str, bool]:
    """The visible text in the model's output, and whether it refused."""
    parts, refused = [], False
    for item in output:
        if _get(item, "type") != "message":
            continue
        for part in _get(item, "content") or []:
            if _get(part, "type") == "output_text":
                parts.append(_get(part, "text", ""))
            elif _get(part, "type") == "refusal":
                refused = True
    return "\n".join(p for p in parts if p).strip(), refused


def _note(turn: TurnResult, name: str) -> None:
    label = ACTIVITY_LABELS.get(name, name)
    if label not in turn.activity:
        turn.activity.append(label)
