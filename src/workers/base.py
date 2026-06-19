"""Base worker class. All workers follow the same shape:

  * subscribe to one or more topics
  * on each message, do some work, optionally publish to other topics
  * shut down cleanly on cancellation

Workers are designed to be started in tasks, one per session ID. The
`WorkerManager` owns the task registry.

Activity tracking
-----------------
Each worker exposes a lightweight activity snapshot for the debug UI:

  * `last_activity_at` — monotonic timestamp of the most recent
    `record_activity()` call.
  * `counters` — named integer counters (e.g. `turns_appended`,
    `insights_emitted`) bumped on each `record_activity(counter)` call.
  * `extras` — worker-specific debug data (e.g. STT buffer state,
    Gatekeeper pending sessions) merged from the `**extras` kwarg.

The `snapshot()` method exposes these to `/api/v1/status`. Workers
MUST call `record_activity()` on each meaningful unit of work — there
is no automatic instrumentation. Counter names should be stable
identifiers (the dashboard keys off them); `extras` may be a dict
whose keys are arbitrary but should be self-describing.
"""

from __future__ import annotations

import asyncio
import time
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
        # Activity tracking — see module docstring. `time.monotonic()`
        # for the timestamp so it's comparable across process restarts
        # and unaffected by wall-clock drift.
        self._last_activity_at: float | None = None
        self._counters: dict[str, int] = {}
        self._extras: dict[str, Any] = {}
        # Crash telemetry — bumped by the done-callback when the
        # worker's task raises an unhandled exception. Surfaced in
        # `snapshot()` so the dashboard can show "this worker died N
        # times" without scraping server logs.
        self._crash_count: int = 0
        self._last_crash_at: float | None = None
        self._last_crash_error: str | None = None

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
                # Record the crash so `snapshot()` can surface it.
                # We don't re-raise from a done-callback (would log a
                # warning and confuse readers).
                self._crash_count += 1
                self._last_crash_at = time.monotonic()
                self._last_crash_error = f"{type(exc).__name__}: {exc}"
                # `exc_info=exc` would re-raise through loguru, but
                # sometimes we get a half-built exc (e.g. NoneType
                # with no args). Print the type + repr for clarity.
                logger.error(
                    "Worker {} crashed (#{}): type={} repr={!r}",
                    self.name,
                    self._crash_count,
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

    def record_activity(self, counter: str = "messages", **extras: Any) -> None:
        """Record that this worker just did something useful.

        Called from inside `run()` at the natural "I just processed a
        message" point. Bumps `counter` in the per-worker counter map
        and merges any `**extras` into the worker-specific debug data
        (the dashboard reads both via `snapshot()`).

        Counter names should be stable identifiers — the dashboard
        keys off them. `extras` may be a dict whose keys are arbitrary
        but should be self-describing (e.g. `current_speaker`,
        `buffer_state`, `pending_sessions`).
        """
        self._last_activity_at = time.monotonic()
        self._counters[counter] = self._counters.get(counter, 0) + 1
        if extras:
            # Merge, not replace — so multiple `record_activity` calls
            # each round can update different keys without clobbering
            # each other. The dashboard reads only the latest snapshot.
            self._extras.update(extras)

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-friendly snapshot of this worker's activity.

        The dashboard polls `/api/v1/status` and consumes this for the
        Worker State panel + the activity log deltas. Fields:

          * `last_activity_at` — `time.monotonic()` of the most recent
            `record_activity()` call, or `null` if the worker has
            never reported activity.
          * `last_activity_age_s` — wall-clock seconds since the most
            recent activity, or `null` if no activity yet.
          * `counters` — `{counter_name: int}` map.
          * `extras` — worker-specific debug data; shape varies by
            worker class.
          * `crash_count` — number of times this worker's task has
            crashed with an unhandled exception. Reset only by
            process restart.
          * `last_crash_at` / `last_crash_age_s` — timestamp of the
            most recent crash, or `null` if the worker has never
            crashed.
          * `last_crash_error` — repr-style summary of the most recent
            crash exception (e.g. `TimeoutError: <repr>`).
        """
        if self._last_activity_at is None:
            age_s: float | None = None
            last_at: float | None = None
        else:
            last_at = self._last_activity_at
            age_s = max(0.0, time.monotonic() - self._last_activity_at)
        if self._last_crash_at is None:
            crash_age_s: float | None = None
        else:
            crash_age_s = max(0.0, time.monotonic() - self._last_crash_at)
        return {
            "last_activity_at": last_at,
            "last_activity_age_s": age_s,
            "counters": dict(self._counters),
            "extras": dict(self._extras),
            "crash_count": self._crash_count,
            "last_crash_age_s": crash_age_s,
            "last_crash_error": self._last_crash_error,
        }
