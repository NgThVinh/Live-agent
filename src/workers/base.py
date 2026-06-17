"""Base worker class. All workers follow the same shape:

  * subscribe to one or more topics
  * on each message, do some work, optionally publish to other topics
  * shut down cleanly on cancellation

Workers are designed to be started in tasks, one per session ID. The
`WorkerManager` owns the task registry.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any

from src.logger import logger
from src.pubsub import MessageBroker, topic_audio, topic_insight, topic_transcript


class Worker(ABC):
    """Abstract worker. Subclasses must implement `run()`."""

    name: str = "worker"

    def __init__(self, broker: MessageBroker) -> None:
        self.broker = broker
        self._task: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()
        # Set when the worker's `run()` has had a chance to register its
        # subscriptions on the broker. Tests can `await worker.wait_ready()`
        # to avoid losing the first message in a race.
        self._ready = asyncio.Event()

    def start(self) -> asyncio.Task[None]:
        if self._task is not None:
            raise RuntimeError(f"Worker {self.name} already started")
        logger.info("Starting worker {}", self.name)
        self._task = asyncio.create_task(self.run(), name=f"worker:{self.name}")

        def _log_failure(task: asyncio.Task[None]) -> None:
            if task.cancelled():
                return
            exc = task.exception()
            if exc is not None:
                # `exc_info=exc` would re-raise through loguru, but
                # sometimes we get a half-built exc (e.g. NoneType
                # with no args). Print the type + repr for clarity.
                logger.error(
                    "Worker {} crashed: type={} repr={!r}",
                    self.name,
                    type(exc).__name__,
                    exc,
                )
                logger.opt(exception=exc).debug("Full traceback for {}", self.name)

        self._task.add_done_callback(_log_failure)
        return self._task

    async def wait_ready(self) -> None:
        """Block until this worker has had a chance to subscribe to the broker.

        Workers create their subscriptions inside their `run()` coroutine.
        If a caller starts a worker and immediately publishes to a topic
        the worker subscribes to, the publish can land before the worker
        has subscribed, and that first message is silently dropped.

        Subclasses should `await self._mark_ready()` after their first
        `async with broker.subscribe(...)` block is entered.
        """
        await self._ready.wait()

    async def _mark_ready(self) -> None:
        self._ready.set()

    async def stop(self) -> None:
        if self._task is None:
            return
        logger.info("Stopping worker {}", self.name)
        self._stopping.set()
        self._task.cancel()
        try:
            await self._task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
        self._task = None

    @abstractmethod
    async def run(self) -> None: ...

    @property
    def is_stopping(self) -> bool:
        return self._stopping.is_set()
