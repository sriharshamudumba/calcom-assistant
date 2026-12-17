"""Test doubles shared by the agent and guardrail tests."""
import asyncio
import json
from types import SimpleNamespace
from typing import Any

import httpx
import openai


class FakeOpenAI:
    """Stands in for openai.AsyncOpenAI: replays scripted responses, records requests."""

    def __init__(self, responses: list[Any], delay: float = 0.0, flag: str | None = None):
        self._responses = list(responses)
        self._delay = delay
        self._flag = flag  # moderation flags any message containing this text
        self.requests: list[dict[str, Any]] = []
        self.moderated: list[str] = []
        self.responses = SimpleNamespace(create=self._create)
        self.moderations = SimpleNamespace(create=self._moderate)

    async def _moderate(self, *, model, input):
        self.moderated.append(input)
        flagged = bool(self._flag and self._flag in input)
        return SimpleNamespace(results=[SimpleNamespace(flagged=flagged)])

    async def _create(self, **kwargs):
        # Copy the list: the agent keeps appending to the same object.
        self.requests.append({**kwargs, "input": list(kwargs["input"])})
        if self._delay:
            await asyncio.sleep(self._delay)
        r = self._responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return _stream(r)


async def _stream(r: dict):
    """The events the agent reads from a streamed response: text deltas, then the final response."""
    for item in r["output"]:
        for part in item.get("content") or []:
            if part.get("type") == "output_text":
                yield SimpleNamespace(type="response.output_text.delta", delta=part["text"])
    status = r.get("status", "completed")
    response = SimpleNamespace(output=r["output"], status=status)
    yield SimpleNamespace(type=f"response.{status}", response=response)


async def _stream(r: dict):
    """The events the agent reads from a streamed response: text deltas, then the final response."""
    for item in r["output"]:
        for part in item.get("content") or []:
            if part.get("type") == "output_text":
                yield SimpleNamespace(type="response.output_text.delta", delta=part["text"])
    status = r.get("status", "completed")
    response = SimpleNamespace(output=r["output"], status=status)
    yield SimpleNamespace(type=f"response.{status}", response=response)


def say(text: str) -> dict:
    """A response whose output is one assistant message."""
    return {"output": [message(text)]}


def message(text: str) -> dict:
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def call(call_id: str, name: str, **args) -> dict:
    return {"type": "function_call", "call_id": call_id, "name": name, "arguments": json.dumps(args)}


def calls(*items) -> dict:
    return {"output": list(items)}


def outputs_of(request) -> list[dict]:
    return [i for i in request["input"] if isinstance(i, dict) and i.get("type") == "function_call_output"]


def known(tools, *uids):
    """Pretend list_bookings already returned these bookings (guardrails require it)."""
    for uid in uids:
        tools._seen_bookings[uid] = {"uid": uid, "title": "Sync", "when": "Thu Jan 17, 3:00 PM"}


def api_error():
    return openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/responses"))