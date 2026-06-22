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
        # Per-session ingress telemetry — bumped every time
        # `audio_ingress` accepts a chunk. Useful for the dashboard to
        # see "chunks arrived at the WS" separately from "chunks reached
        # the STT worker" (the gap between the two surfaces drops /
        # back-pressure / WS reconnects).
        self._audio_chunks_received: dict[str, int] = {}
        self._audio_chunks_invalid: dict[str, int] = {}
        self._audio_ingest_clients: dict[str, int] = {}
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
                    session_id,
                    alive,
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

    # ---- per-session ingress telemetry (read by /api/v1/status) ----

    def bump_audio_chunks(self, session_id: str, *, invalid: bool = False) -> None:
        """Increment the per-session audio-chunk counter.

        Called by the ingress WebSocket for every chunk it accepts
        (or rejects as invalid). Reset on session close via
        `clear_session_telemetry` — which the WS handler also calls.
        """
        if invalid:
            self._audio_chunks_invalid[session_id] = self._audio_chunks_invalid.get(session_id, 0) + 1
        else:
            self._audio_chunks_received[session_id] = self._audio_chunks_received.get(session_id, 0) + 1

    def attach_ingest_client(self, session_id: str) -> None:
        """Track an active ingress WS for `session_id`."""
        self._audio_ingest_clients[session_id] = self._audio_ingest_clients.get(session_id, 0) + 1

    def detach_ingest_client(self, session_id: str) -> None:
        cur = self._audio_ingest_clients.get(session_id, 0)
        if cur <= 1:
            self._audio_ingest_clients.pop(session_id, None)
        else:
            self._audio_ingest_clients[session_id] = cur - 1

    def clear_session_telemetry(self, session_id: str) -> None:
        """Reset counters when the WS asks for a fresh start."""
        self._audio_chunks_received.pop(session_id, None)
        self._audio_chunks_invalid.pop(session_id, None)

    def session_telemetry(self, session_id: str) -> dict[str, object]:
        """Read-only snapshot of the per-session ingress counters."""
        return {
            "audio_chunks_received": self._audio_chunks_received.get(session_id, 0),
            "audio_chunks_invalid": self._audio_chunks_invalid.get(session_id, 0),
            "ingest_clients_open": self._audio_ingest_clients.get(session_id, 0),
        }

    def all_session_ids(self) -> list[str]:
        """Union of every session the manager has any state for."""
        return list(
            set(self._stt_workers.keys())
            | set(self._audio_chunks_received.keys())
            | set(self._audio_ingest_clients.keys())
        )

    @property
    def stt_provider(self) -> dict[str, object]:
        """Read-only summary of the active STT backend.

        Used by `/api/v1/status` so the dashboard can show which
        transcription engine is handling the chunks — and which model.
        Batch STT services also surface their VAD backend (e.g. `silero`
        with threshold) so operators can confirm the active segmentation
        strategy at a glance.
        """
        cls = type(self.stt).__name__
        # Map concrete class names to a short label.
        provider = {
            "DeepgramSttService": "deepgram",
            "GeminiSttService": "gemini",
            "MockSttService": "mock",
        }.get(cls, cls)
        info: dict[str, object] = {"provider": provider, "class": cls}
        # Concrete services stash config under these attribute names.
        for attr in ("model", "language", "sample_rate", "encoding"):
            if hasattr(self.stt, attr):
                info[attr] = getattr(self.stt, attr)
        # Batch STT carries its VAD on a `vad` property. Surface the impl
        # name + threshold so the operator console shows what's segmenting
        # the audio.
        if hasattr(self.stt, "vad"):
            vad_obj = self.stt.vad
            vad_cls = type(vad_obj).__name__
            vad_provider = {
                "WebRtcVad": "webrtcvad",
                "SileroVad": "silero",
                "NoopVad": "noop",
            }.get(vad_cls, vad_cls)
            info["vad"] = vad_provider
            # Surface the silero threshold when applicable so operators
            # can confirm tuning without grepping .env.
            if hasattr(vad_obj, "_threshold"):
                info["vad_threshold"] = vad_obj._threshold
        return info
