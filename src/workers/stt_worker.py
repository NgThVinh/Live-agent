"""STT worker.

Per session: subscribes to `audio_stream.<session_id>`, feeds the audio
chunks into the configured `SttService`, applies the `RoleMapper` to
attribute each final segment to a semantic role (practitioner / patient
/ other), and publishes the stitched per-speaker turn to
`transcript.<session_id>`.

Speaker-turn desegmentation
---------------------------
Each `SttService` yields per-chunk `TranscriptSegment`s (`kind="partial"`)
plus per-endpoint `TranscriptSegment`s (`kind="final"`). The worker feeds
every yielded segment into a per-session `SpeakerTurnBuffer`, which
aggregates the partials via `TextStitcher.merge()` and emits a
`SpeakerTurn` exactly once on the matching `kind="final"` segment.

The worker publishes the `SpeakerTurn` to the broker as a
`TranscriptSegment(text=turn.text, speaker=turn.speaker, ...)` with NO
`kind` marker and NO `is_final` flag — the broker contract guarantees
every published segment is the final stitched turn for its
`(session_id, speaker)` window. Partials are absorbed in-process and
never reach the broker.

At session-end (the `finally` block), the buffer's `flush_session()`
emits any pending partials as `SpeakerTurn`s (best-effort delivery of
incomplete-final utterances).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from src.diarization import RoleMapper
from src.logger import logger
from src.pubsub import MessageBroker, topic_audio, topic_transcript
from src.schemas.audio import AudioChunk
from src.schemas.transcript import TranscriptSegment
from src.transcription import SpeakerTurn, SpeakerTurnBuffer, SttService
from src.workers.base import Worker


@asynccontextmanager
async def _audio_chunks_from(
    broker: MessageBroker,
    session_id: str,
    worker: "SttWorker",
) -> AsyncIterator[AsyncIterator[AudioChunk]]:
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

    **Debug instrumentation.** The pump task records its own activity
    (`pump_chunks_dequeued`, `pump_last_at`, `pump_errors`) directly on
    the worker via `record_activity(counter, **extras)`. This is the
    single source of truth for "the pump is alive AND consuming audio".
    A gap between `chunks in` (ingress) and `pump_chunks_dequeued` means
    chunks reached the server but the pump died / is stuck.
    """
    queue: asyncio.Queue[AudioChunk] = asyncio.Queue()
    ended = asyncio.Event()

    async with broker.subscribe(topic_audio(session_id)) as sub:
        async def pump() -> None:
            # Mark the pump as alive so the dashboard sees it.
            worker.record_activity(
                "pumps_started", pump_alive=True, pump_started_at=time.monotonic()
            )
            while not ended.is_set():
                try:
                    msg = await sub.get(timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                except Exception as e:  # noqa: BLE001
                    logger.exception("STT pump crashed session={}", session_id)
                    worker.record_activity(
                        "pump_errors",
                        pump_alive=False,
                        pump_last_error=f"{type(e).__name__}: {e}",
                    )
                    return
                if isinstance(msg, dict):
                    # Redis path yields dicts; rehydrate
                    msg = AudioChunk.model_validate(msg)
                await queue.put(msg)
                # Bump after a successful enqueue — the dashboard
                # watches the deltas to detect "pump is alive but
                # queue is stuck" (rare, but worth a counter).
                worker.record_activity(
                    "pump_chunks_dequeued",
                    pump_alive=True,
                    pump_last_at=time.monotonic(),
                    pump_queue_size=queue.qsize(),
                )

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
    """One STT worker per session. Idempotent start/stop.

    Owns a per-session `SpeakerTurnBuffer` that desegments the
    `SttService`'s partial/final segments into coherent per-speaker
    turns before publishing to the broker.
    """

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
        # Per-session speaker-turn buffer. Lifetime is the worker's
        # task lifetime (WorkerManager cancels the task at session-end,
        # which GC's the buffer).
        self._turn_buffer = SpeakerTurnBuffer()

    async def run(self) -> None:
        logger.info("SttWorker.run ENTER session={}", self.session_id)
        try:
            async with _audio_chunks_from(self.broker, self.session_id, self) as chunks:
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
                    # Instrument: bump the partial/final counter so the
                    # Worker State panel can show "what is the STT
                    # pipeline producing right now?". Both partials and
                    # finals are counted; the `turns_emitted` counter
                    # (incremented inside `_publish_turn`) is the
                    # post-buffer figure — one per speaker turn.
                    if seg.kind == "final":
                        self.record_activity("finals_received")
                    else:
                        self.record_activity(
                            "partials_received",
                            current_speaker=seg.speaker,
                            buffer_state=self._turn_buffer.snapshot(self.session_id),
                            pump_alive=self._extras.get("pump_alive"),
                            pump_last_at=self._extras.get("pump_last_at"),
                        )
                    # Feed every yielded segment (partial or final) into
                    # the per-session buffer. The buffer emits a
                    # `SpeakerTurn` exactly once on the matching final.
                    turn = self._turn_buffer.feed(seg)
                    if turn is None:
                        # Partial: buffered, not published.
                        continue
                    await self._publish_turn(turn)
        except asyncio.CancelledError:
            logger.info("SttWorker.run CANCELLED session={}", self.session_id)
            raise
        except Exception:
            logger.exception("SttWorker.run EXCEPTION session={}", self.session_id)
            raise
        finally:
            # Best-effort flush of any partials still buffered at
            # session-end (e.g., a speaker is mid-sentence when the
            # session ends). Publish each as a stitched turn (no
            # `kind` marker, no `is_final` flag — broker contract).
            for turn in self._turn_buffer.flush_session(self.session_id):
                await self._publish_turn(turn)
            logger.info(
                "SttWorker.run EXIT session={} task_done={}",
                self.session_id,
                self._task.done() if self._task else "no-task",
            )

    async def _publish_turn(self, turn: SpeakerTurn) -> None:
        """Publish a buffer-emitted `SpeakerTurn` as a `TranscriptSegment`.

        The published segment carries the `SpeakerTurn`'s fields
        directly (`text`, `speaker`, `speaker_role`, `start_ms`,
        `end_ms`, `session_id`) and leaves `kind` unset. The broker
        contract guarantees every published segment is the final
        stitched turn for its `(session_id, speaker)` window; the
        `kind` marker is redundant and the consumer doesn't need it.
        """
        seg = TranscriptSegment(
            session_id=turn.session_id,
            speaker=turn.speaker,
            speaker_role=turn.speaker_role,
            text=turn.text,
            start_ms=turn.start_ms,
            end_ms=turn.end_ms,
            # `kind` is intentionally NOT set — the broker path
            # carries only stitched final turns by contract.
        )
        await self.broker.publish(topic_transcript(self.session_id), seg)
        # Instrument: a turn just hit the broker. Refresh the buffer
        # snapshot so the Worker State panel reflects the post-emit
        # state (the buffer's pending partials are visible there).
        self.record_activity(
            "turns_emitted",
            current_speaker=turn.speaker,
            buffer_state=self._turn_buffer.snapshot(self.session_id),
        )
        logger.debug(
            "STT→transcript session={} speaker={} role={} text={!r}",
            seg.session_id,
            seg.speaker,
            seg.speaker_role.value,
            seg.text[:60],
        )
