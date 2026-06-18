"""Worker manager — owns the lifecycle of all workers for one process.

One `WorkerManager` is created in the FastAPI lifespan. It:
  * starts the global workers (context, summarizer, copilot, gatekeeper,
    extractor) once
  * creates a per-session `SttWorker` on first audio chunk for that session
  * tears everything down on shutdown
"""

from __future__ import annotations

import asyncio

from src.config.scribe import GatekeeperSettings
from src.diarization import RoleMapper
from src.logger import logger
from src.memory import MemoryStore
from src.pubsub import MessageBroker
from src.transcription import SttService
from src.workers.base import Worker
from src.workers.context_worker import ContextWorker
from src.workers.copilot_worker import CopilotWorker
from src.workers.extraction_worker import ExtractionWorker
from src.workers.gatekeeper_worker import GatekeeperWorker
from src.workers.stt_worker import SttWorker
from src.workers.summarization_worker import SummarizationWorker


class WorkerManager:
    """Owns the worker fleet for a single process."""

    def __init__(
        self,
        broker: MessageBroker,
        memory: MemoryStore,
        stt: SttService,
        role_mapper: RoleMapper,
        gatekeeper_settings: GatekeeperSettings,
    ) -> None:
        self.broker = broker
        self.memory = memory
        self.stt = stt
        self.role_mapper = role_mapper
        self.gatekeeper_settings = gatekeeper_settings
        self._global_workers: list[Worker] = []
        self._stt_workers: dict[str, SttWorker] = {}
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        await self.broker.start()
        # Spin up the process-wide workers. The gatekeeper sits between
        # STT and the extractor; the existing context/copilot/summarizer
        # continue to subscribe to transcript.* unchanged.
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
        # Stop per-session STT workers first (they're reading from
        # session audio topics), then the globals.
        for w in list(self._stt_workers.values()):
            await w.stop()
        self._stt_workers.clear()
        for w in self._global_workers:
            await w.stop()
        self._global_workers.clear()
        await self.broker.stop()
        self._started = False
        logger.info("WorkerManager stopped")

    async def ensure_stt_for(self, session_id: str) -> SttWorker:
        """Idempotently start the per-session STT worker and wait until
        it has registered its subscription on the broker.

        If a previous worker for this session died (its asyncio.Task is
        done), we evict it and spin up a fresh one — otherwise we'd
        silently hand the caller a dead task that can never produce
        transcripts again, and the only sign of trouble would be an
        empty live feed. This is the second line of defense behind
        `GeminiSttService.transcribe()`'s own session-reopen loop.

        We also `await wait_ready()` on a freshly created worker so the
        caller's first `broker.publish(audio_stream.<sid>)` cannot land
        before the subscription exists (the subscriptions are registered
        inside `SttWorker.run`, which runs as a separate task).
        """
        existing = self._stt_workers.get(session_id)
        if existing is not None:
            alive = existing._task is not None and not existing._task.done()  # noqa: SLF001
            if alive:
                logger.debug(
                    "ensure_stt_for session={} reuse existing worker alive={}",
                    session_id, alive,
                )
                return existing
            logger.warning(
                "ensure_stt_for session={} previous worker is DEAD, restarting",
                session_id,
            )
            self._stt_workers.pop(session_id, None)
        worker = SttWorker(self.broker, self.stt, self.role_mapper, session_id)
        worker.start()
        self._stt_workers[session_id] = worker
        logger.info("Started STT worker for session={}", session_id)
        await worker.wait_ready()
        return worker