"""STT worker.

Per session: subscribes to `audio_stream.<session_id>`, feeds the audio
chunks into the configured `SttService`, applies the `RoleMapper` to
attribute each final segment to a semantic role (practitioner / patient
/ other), and publishes every transcript segment to `transcript.<session_id>`.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from src.diarization import RoleMapper
from src.logger import logger
from src.pubsub import MessageBroker, topic_audio, topic_transcript
from src.schemas.audio import AudioChunk
from src.schemas.transcript import TranscriptSegment
from src.transcription import SttService
from src.workers.base import Worker


@asynccontextmanager
async def _audio_chunks_from(broker: MessageBroker, session_id: str) -> AsyncIterator[AsyncIterator[AudioChunk]]:
    """Subscribe to a session's audio topic and yield an async iterator.

    The trick: we want `stt.transcribe()` to pull from the subscription,
    but the subscription is itself an async iterator. We hand back a
    thin adapter that pops items from an in-process queue and feeds them
    into the STT service.

    **Race-condition note.** The audio subscription MUST be registered on
    the broker *before* we yield the iterator — otherwise the caller
    (typically `SttWorker.run`) can `await self._mark_ready()` and a
    concurrent producer (ingress WebSocket, `test_push`) will publish
    audio chunks before the pump has subscribed, silently dropping the
    first chunks (and therefore the first transcript). To avoid this, we
    open the subscription synchronously and start the pump task after it
    is already registered.
    """
    queue: asyncio.Queue[AudioChunk] = asyncio.Queue()
    ended = asyncio.Event()

    async with broker.subscribe(topic_audio(session_id)) as sub:
        async def pump() -> None:
            while not ended.is_set():
                try:
                    msg = await sub.get(timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if isinstance(msg, dict):
                    # Redis path yields dicts; rehydrate
                    msg = AudioChunk.model_validate(msg)
                await queue.put(msg)

        task = asyncio.create_task(pump(), name=f"stt-pump:{session_id}")
        try:
            yield _drain(queue)
        finally:
            ended.set()
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass


async def _drain(q: asyncio.Queue[AudioChunk]) -> AsyncIterator[AudioChunk]:
    while True:
        item = await q.get()
        yield item


class SttWorker(Worker):
    """One STT worker per session. Idempotent start/stop."""

    def __init__(
        self,
        broker: MessageBroker,
        stt: SttService,
        role_mapper: RoleMapper,
        session_id: str,
    ) -> None:
        super().__init__(broker)
        self.stt = stt
        self.role_mapper = role_mapper
        self.session_id = session_id
        self.name = f"stt:{session_id}"

    async def run(self) -> None:
        logger.info("SttWorker.run ENTER session={}", self.session_id)
        try:
            async with _audio_chunks_from(self.broker, self.session_id) as chunks:
                await self._mark_ready()
                logger.info("SttWorker ready, starting transcribe session={}", self.session_id)
                async for seg in self.stt.transcribe(self.session_id, chunks):
                    if self.is_stopping:
                        break
                    # Attribute the segment to a semantic role. The role
                    # mapper is pure (no I/O) so this is safe on every
                    # segment including partials.
                    seg.speaker_role = self.role_mapper.map_role(
                        seg.session_id, seg.speaker
                    )
                    await self.broker.publish(topic_transcript(self.session_id), seg)
                    logger.debug(
                        "STT→transcript session={} kind={} speaker={} role={} text={!r}",
                        seg.session_id,
                        seg.kind,
                        seg.speaker,
                        seg.speaker_role.value,
                        seg.text[:60],
                    )
        except asyncio.CancelledError:
            logger.info("SttWorker.run CANCELLED session={}", self.session_id)
            raise
        except Exception:
            logger.exception("SttWorker.run EXCEPTION session={}", self.session_id)
            raise
        finally:
            logger.info("SttWorker.run EXIT session={} task_done={}", self.session_id, self._task.done() if self._task else "no-task")
