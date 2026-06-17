"""In-process broker — perfect for the POC, unit tests, and single-process runs.

Backed by `asyncio.Queue` per subscription. No thread-safety, no persistence.
If you need scale-out, switch PUBSUB_BACKEND=redis and use `RedisBroker`.
"""

from __future__ import annotations

import asyncio

from pydantic import BaseModel

from src.logger import logger
from src.pubsub.broker import MessageBroker, Subscription


class MemoryBroker(MessageBroker):
    """Single-process pub/sub. Topics are exact-match unless the pattern ends with `*`."""

    def __init__(self) -> None:
        self._subs: list[Subscription] = []
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        logger.debug("MemoryBroker started")

    async def stop(self) -> None:
        # Drain subscriptions so workers waiting on `.get()` unblock.
        for sub in list(self._subs):
            sub._closed = True
        self._subs.clear()
        self._started = False
        logger.debug("MemoryBroker stopped")

    async def publish(self, topic: str, message: BaseModel) -> None:
        if not self._started:
            raise RuntimeError("MemoryBroker.publish() called before start()")
        delivered = 0
        for sub in self._subs:
            if sub._matches(topic):
                sub._deliver(message)
                delivered += 1
        logger.debug("Published to topic={} delivered_to={}", topic, delivered)
        # Yield to the event loop so worker tasks waiting on a subscription
        # can actually be scheduled to consume the message we just delivered.
        # Without this, a tight loop of `await broker.publish(...)` calls
        # would starve every other coroutine in the process.
        await asyncio.sleep(0)

    def subscribe(self, topic_pattern: str) -> Subscription:
        return Subscription(self, topic_pattern)

    # Internal — invoked by `Subscription.__aenter__/__aexit__`
    async def _register(self, sub: Subscription) -> None:
        self._subs.append(sub)
        logger.debug("Subscribed to {}", sub.topic_pattern)

    async def _unregister(self, sub: Subscription) -> None:
        if sub in self._subs:
            self._subs.remove(sub)
        logger.debug("Unsubscribed from {}", sub.topic_pattern)
