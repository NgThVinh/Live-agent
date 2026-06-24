"""STT → broker adapter.

Consumes `SpeechEvent`s from a LiveKit `RecognizeStream` and publishes
final transcripts to the broker. Mirrors the LiveKit agent event model
(`SpeechEventType`) onto our existing pub/sub pipeline:

    SpeechEvent (LiveKit)               TranscriptSegment (broker)
    ──────────────────────────          ──────────────────────────
    START_OF_SPEECH        ─→           (vad_speech_start activity)
    INTERIM_TRANSCRIPT     ─→           (dropped — partial, may rerun)
    PREFLIGHT_TRANSCRIPT   ─→           (dropped — preemptive, not final)
    FINAL_TRANSCRIPT       ─→           one TranscriptSegment per alt
    END_OF_SPEECH          ─→           (vad_speech_end activity)
    RECOGNITION_USAGE      ─→           (stt_usage activity with seconds)

The adapter is intentionally a thin, stateless object: the only state
is the constructor parameters. It does NOT extend `Worker` — its caller
(`SessionBridge`) is the unit that owns the asyncio task and surfaces
activity to the dashboard. This keeps the adapter easy to unit-test
without spinning up the broker machinery.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from livekit.agents.stt import (
    RecognizeStream,
    SpeechData,
    SpeechEvent,
    SpeechEventType,
)

from src.logger import logger
from src.pubsub import MessageBroker, topic_transcript
from src.schemas.transcript import TranscriptSegment
from src.transcription.role_resolver import RoleResolver

if TYPE_CHECKING:
    pass


# Type alias for the activity recorder callback. Sessions pass in
# `Worker.record_activity` (or a stand-in for tests).
ActivityRecorder = Callable[..., None]


class STTEventAdapter:
    """Bridge a LiveKit `RecognizeStream` onto the broker pipeline.

    Parameters
    ----------
    session_id
        The session these segments belong to; embedded in every
        published `TranscriptSegment` and used by the role resolver.
    recognize_stream
        The LiveKit `RecognizeStream` to drain. The adapter iterates
        `__aiter__` and exits when the stream raises `StopAsyncIteration`.
    broker
        The pub/sub broker to publish final transcripts to.
    role_resolver
        Maps `(speaker_id, is_primary)` → `SpeakerRole` (PATIENT /
        PRACTITIONER / OTHER).
    activity_recorder
        Callback invoked for non-transcript activity events (VAD onsets,
        usage metrics). Tests pass a recorder; production wires this to
        `SessionBridge.record_activity`.
    """

    def __init__(
        self,
        session_id: str,
        *,
        recognize_stream: RecognizeStream,
        broker: MessageBroker,
        role_resolver: RoleResolver,
        activity_recorder: ActivityRecorder,
    ) -> None:
        self._session_id = session_id
        self._stream = recognize_stream
        self._broker = broker
        self._role_resolver = role_resolver
        self._activity = activity_recorder
        self._topic = topic_transcript(session_id)

    async def run(self) -> None:
        """Drain `recognize_stream` until EOF.

        Each `SpeechEvent` is dispatched to its handler. Exceptions
        raised by the stream (other than `StopAsyncIteration`) propagate
        so the caller can decide whether to reconnect.
        """
        logger.debug("STTEventAdapter started for session={}", self._session_id)
        async for event in self._stream:
            await self._dispatch(event)
        logger.debug("STTEventAdapter drained for session={}", self._session_id)

    async def _dispatch(self, event: SpeechEvent) -> None:
        if event.type == SpeechEventType.START_OF_SPEECH:
            self._activity("vad_speech_start")
            return

        if event.type == SpeechEventType.END_OF_SPEECH:
            self._activity("vad_speech_end")
            return

        if event.type == SpeechEventType.RECOGNITION_USAGE:
            if event.recognition_usage is None:
                # Plugin contract violation; log and skip. We can't
                # raise — adapters run in fire-and-forget tasks.
                logger.warning(
                    "RECOGNITION_USAGE without recognition_usage payload (session={})",
                    self._session_id,
                )
                return
            self._activity(
                "stt_usage",
                audio_duration=event.recognition_usage.audio_duration,
            )
            return

        if event.type == SpeechEventType.FINAL_TRANSCRIPT:
            await self._handle_final(event)
            return

        # INTERIM_TRANSCRIPT and PREFLIGHT_TRANSCRIPT are intentionally
        # dropped — they represent partial, possibly-rerunning results.
        # See module docstring.

    async def _handle_final(self, event: SpeechEvent) -> None:
        last_speaker: str | None = None
        for alt in event.alternatives:
            seg = self._to_segment(alt)
            await self._broker.publish(self._topic, seg)
            last_speaker = seg.speaker

        self._activity(
            "transcripts_emitted",
            count=len(event.alternatives),
            last_speaker=last_speaker,
        )

    def _to_segment(self, alt: SpeechData) -> TranscriptSegment:
        role = self._role_resolver.resolve(
            self._session_id,
            alt.speaker_id,
            is_primary=alt.is_primary_speaker,
        )
        return TranscriptSegment(
            session_id=self._session_id,
            speaker=alt.speaker_id or "",
            speaker_role=role,
            kind=None,
            text=alt.text,
            start_ms=int(alt.start_time * 1000),
            end_ms=int(alt.end_time * 1000),
            confidence=alt.confidence,
        )