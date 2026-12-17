"""One asyncio loop in a background thread.

Streamlit runs the page script synchronously on every click, but our cal.com and
OpenAI clients are async and must stay on one event loop, so they all live here.
"""
from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future
from typing import Any, Coroutine, TypeVar

T = TypeVar("T")


class BackgroundLoop:
    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def submit(self, coro: Coroutine[Any, Any, T]) -> Future[T]:
        """Start the coroutine and return at once; call .result() to wait for it."""
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def run(self, coro: Coroutine[Any, Any, T], timeout: float = 180) -> T:
        return self.submit(coro).result(timeout)
