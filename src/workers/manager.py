"""Worker manager — owns the lifecycle of all global workers for one process.

One `WorkerManager` is created in the FastAPI lifespan. It starts the
process-wide workers (context, summarizer, copilot, gatekeeper,
extractor) once and tears them down on shutdown.

Per-session STT used to be the manager's responsibility too — each
session lazily spawned its own `SttWorker` on first audio chunk. With
the LiveKit integration that ownership moved to
`LiveKitRoomManager`, which subscribes to the room's audio tracks and
publishes `TranscriptSegment`s onto the broker directly.
"""

from __future__ import annotations

import asyncio

from src.config.scribe import GatekeeperSettings
from src.logger import logger
from src.memory import MemoryStore
from src.pubsub import MessageBroker
from src.workers.base import Worker
from src.workers.context_worker import ContextWorker
from src.workers.copilot_worker import CopilotWorker
from src.workers.extraction_worker import ExtractionWorker
from src.workers.gatekeeper_worker import GatekeeperWorker
from src.workers.summarization_worker import SummarizationWorker


class WorkerManager:
    """Owns the process-wide worker fleet."""

    def __init__(
        self,
        broker: MessageBroker,
        memory: MemoryStore,
        gatekeeper_settings: GatekeeperSettings,
    ) -> None:
        self.broker = broker
        self.memory = memory
        self.gatekeeper_settings = gatekeeper_settings
        self._global_workers: list[Worker] = []
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        await self.broker.start()
        # Spin up the process-wide workers. They all subscribe to the
        # same `transcript.*` / `insight.*` / `form_update.*` topics —
        # STT output flows through them in turn.
        for w in (
            ContextWorker(self.broker, self.memory),
            SummarizationWorker(self.broker, self.memory),
            CopilotWorker(self.broker, self.memory),
            GatekeeperWorker(self.broker, self.gatekeeper_settings),
            ExtractionWorker(self.broker),
        ):
            w.start()
            self._global_workers.append(w)
        # Block until every global worker has registered its
        # subscriptions on the broker. Otherwise the first transcript
        # arriving immediately after lifespan boot can land before the
        # wildcard subscribers exist and be silently dropped.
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