"""Pub/Sub broker abstraction.

The whole pipeline (ingress → STT → gatekeeper → extractor → egress) is
wired through a topic-based broker. The `MessageBroker` protocol lets
us swap an in-process `MemoryBroker` (default for the POC) for a real
`RedisBroker` when we scale out workers.

Topic convention:
    audio_stream.<session_id>            raw audio chunks
    transcript.<session_id>              STT output (partial + final)
    trigger_llm_extraction.<session_id>  Gatekeeper releases
    insight.<session_id>                 Gemini copilot output
    form_update.<session_id>             incremental extraction payload
    context.summarize.<session_id>       summarizer control
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from pydantic import BaseModel


def topic_audio(session_id: str) -> str:
    return f"audio_stream.{session_id}"


def topic_transcript(session_id: str) -> str:
    return f"transcript.{session_id}"


def topic_trigger_llm(session_id: str) -> str:
    return f"trigger_llm_extraction.{session_id}"


def topic_insight(session_id: str) -> str:
    return f"insight.{session_id}"


def topic_form_update(session_id: str) -> str:
    return f"form_update.{session_id}"


def topic_wildcard(prefix: str) -> str:
    """Subscribe to every session for a given channel prefix (e.g. `transcript.>`)."""
    return f"{prefix}*"


@runtime_checkable
class MessageBroker(Protocol):
    """Async pub/sub interface. Implementations: MemoryBroker, RedisBroker."""

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def publish(self, topic: str, message: BaseModel) -> None: ...
    def subscribe(self, topic_pattern: str) -> "Subscription": ...


class Subscription:
    """An async iterator over messages on one or more topics.

    Use as an async context manager; messages are yielded in publish order.
    A `ready` event is set as soon as the broker has registered the
    subscription, so callers that immediately publish after constructing
    a subscription can `await sub.ready.wait()` to avoid losing the
    first message.
    """

    def __init__(self, broker: MessageBroker, topic_pattern: str) -> None:
        self._broker = broker
        self._pattern = topic_pattern
        self._queue: asyncio.Queue[BaseModel] = asyncio.Queue()
        self._closed = False
        self.ready = asyncio.Event()

    @property
    def topic_pattern(self) -> str:
        return self._pattern

    async def __aenter__(self) -> "Subscription":
        await self._broker._register(self)  # type: ignore[attr-defined]
        self.ready.set()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self._broker._unregister(self)  # type: ignore[attr-defined]
        self._closed = True

    async def __aiter__(self) -> AsyncIterator[BaseModel]:
        while not self._closed:
            msg = await self._queue.get()
            yield msg

    async def get(self, timeout: float | None = None) -> BaseModel:
        if timeout is None:
            return await self._queue.get()
        return await asyncio.wait_for(self._queue.get(), timeout=timeout)

    def _matches(self, topic: str) -> bool:
        pat = self._pattern
        if pat == topic:
            return True
        if pat.endswith("*"):
            return topic.startswith(pat[:-1])
        if pat.endswith(".*"):
            return topic == pat[:-1] or topic.startswith(pat)
        return False

    def _deliver(self, message: BaseModel) -> None:
        if not self._closed:
            self._queue.put_nowait(message)
