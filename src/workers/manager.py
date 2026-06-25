"""Worker manager — owns the lifecycle of all global workers for one process.

One `WorkerManager` is created in the FastAPI lifespan. It starts the
process-wide workers (context, summarizer, copilot, form_extraction)
once and tears them down on shutdown.

The form_extraction worker is exposed on the manager (`manager.form_extraction`)
so `SessionBridge.aclose()` can call `request_force_flush(sid)` directly
without going through the broker.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from src.config.scribe import FormExtractionSettings
from src.logger import logger
from src.memory import MemoryStore
from src.persistence import PersistentStore
from src.pubsub import MessageBroker
from src.workers.base import Worker
from src.workers.context_worker import ContextWorker
from src.workers.copilot_worker import CopilotWorker
from src.workers.form_extraction_worker import FormExtractionWorker
from src.workers.summarization_worker import SummarizationWorker

if TYPE_CHECKING:
    from collections.abc import Callable

    from src.agents.agui_event_bus import AGUIEventBus
    from src.agents.form_registry import FormSpec
    from src.forms_runtime.y_bridge import YBridge


class WorkerManager:
    """Owns the process-wide worker fleet."""

    def __init__(
        self,
        broker: MessageBroker,
        memory: MemoryStore,
        form_extraction_settings: FormExtractionSettings,
        persistent_store: PersistentStore,
        y_bridge_factory: "Callable[[str], YBridge] | None" = None,
    ) -> None:
        self.broker = broker
        self.memory = memory
        self.form_extraction_settings = form_extraction_settings
        self.persistent_store = persistent_store
        # Optional YBridge factory. When set, the form-extraction
        # worker writes releases through the bridge (which handles
        # audit log + live WS fan-out) instead of relying on the
        # `form_update` broker topic — the AGUI bus drops that topic
        # silently, so without this wire-up the live FORM tab never
        # updates.
        self._y_bridge_factory = y_bridge_factory
        self._global_workers: list[Worker] = []
        self._started = False
        self.form_extraction: FormExtractionWorker | None = None
        self._buses: dict[str, Any] = {}
        # Per-session locks serialise the create+start+assign window
        # in `ensure_bus`. Two concurrent SSE connects for the same
        # session_id must not both create a new bus; the lock makes
        # the second caller observe the first caller's bus.
        # Live-tail subscribers do NOT hold this lock — multiple
        # subscribers per bus are still fine.
        self._bus_locks: dict[str, asyncio.Lock] = {}

    async def start(self) -> None:
        if self._started:
            return
        await self.broker.start()

        # Order matters: register the form_extraction worker on
        # `self.form_extraction` so callers (SessionBridge) can find it
        # before the worker tasks start.
        self.form_extraction = FormExtractionWorker(
            broker=self.broker,
            memory=self.memory,
            settings=self.form_extraction_settings,
            persistent_store=self.persistent_store,
            y_bridge_factory=self._y_bridge_factory,
        )

        for w in (
            ContextWorker(self.broker, self.memory),
            SummarizationWorker(self.broker, self.memory),
            CopilotWorker(self.broker, self.memory),
            self.form_extraction,
        ):
            w.start()
            self._global_workers.append(w)

        # Block until every global worker has registered its
        # subscriptions on the broker.
        await asyncio.gather(*(w.wait_ready() for w in self._global_workers))
        self._started = True
        logger.info("WorkerManager started ({} global workers)", len(self._global_workers))

    async def stop(self) -> None:
        for w in self._global_workers:
            await w.stop()
        self._global_workers.clear()
        await self.broker.stop()
        self._started = False
        logger.info("WorkerManager stopped")

    async def ensure_bus(
        self,
        session_id: str,
        broker: MessageBroker,
        persistent_store: PersistentStore,
        form_spec: "FormSpec",
    ) -> "AGUIEventBus":
        from src.agents.agui_event_bus import AGUIEventBus

        # Per-session lock: serialise the create+start+assign window
        # so two concurrent connects cannot both build a bus. The
        # lock is created lazily and only held across the slow path;
        # live-tail subscribers do not acquire it.
        lock = self._bus_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            bus = self._buses.get(session_id)
            if bus is not None:
                return bus
            bus = AGUIEventBus(
                session_id=session_id,
                broker=broker,
                persistent_store=persistent_store,
                form_spec=form_spec,
            )
            await bus.start()
            self._buses[session_id] = bus
            return bus

    async def shutdown_bus(self, session_id: str) -> None:
        # Acquire the same per-session lock as `ensure_bus` so a
        # concurrent ensure+shutdown for the same session_id cannot
        # race: shutdown must observe the bus that ensure is creating
        # (or vice-versa) atomically, otherwise shutdown could pop a
        # bus and `await bus.stop()` after ensure_bus has already
        # installed a fresh bus of a new generation.
        lock = self._bus_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            bus = self._buses.pop(session_id, None)
            if bus is not None:
                await bus.stop()