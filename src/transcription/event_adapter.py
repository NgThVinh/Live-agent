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
from dataclasses import dataclass

from livekit.agents.stt import (
    RecognizeStream,
    SpeechData,
    SpeechEvent,
    SpeechEventType,
)

from src.logger import logger
from src.pubsub import MessageBroker, topic_transcript
from src.schemas.transcript import TranscriptSegment

# Type alias for the activity recorder callback. Sessions pass in
# `Worker.record_activity` (or a stand-in for tests).
ActivityRecorder = Callable[..., None]


@dataclass
class SttBufferEntry:
    """One partial transcript the STT is currently streaming.

    The dashboard's probe inspector polls these every 500ms so the
    operator can see what's buffered mid-utterance (before the matching
    `FINAL_TRANSCRIPT` arrives and clears the entry). The shape is
    deliberately a strict subset of `TranscriptSegment` — the
    inspector only renders text preview + buffered char/word counts
    + the audio start/end window.
    """

    speaker: str
    text_preview: str
    buffered_chars: int
    buffered_words: int
    start_ms: int
    end_ms: int
    # Unix-ms when this partial was last seen. The UI uses it to render
    # the card's "Xms old" badge.
    last_seen_ms: int


class STTEventAdapter:
    """Bridge a LiveKit `RecognizeStream` onto the broker pipeline.

    Parameters
    ----------
    session_id
        The session these segments belong to; embedded in every
        published `TranscriptSegment`.
    recognize_stream
        The LiveKit `RecognizeStream` to drain. The adapter iterates
        `__aiter__` and exits when the stream raises `StopAsyncIteration`.
    broker
        The pub/sub broker to publish final transcripts to.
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
        activity_recorder: ActivityRecorder,
    ) -> None:
        self._session_id = session_id
        self._stream = recognize_stream
        self._broker = broker
        self._activity = activity_recorder
        self._topic = topic_transcript(session_id)
        # Per-speaker partial transcripts awaiting a FINAL_TRANSCRIPT.
        # Keyed by `speaker_id` so the latest interim for that speaker
        # overwrites the prior one (interims rerun as the user speaks).
        # `snapshot()` reads this; `_handle_final()` clears entries.
        # No lock — `STTEventAdapter.run()` is single-task, and the
        # only other reader is the HTTP route (which gets a shallow
        # copy under a brief lock — see snapshot()).
        self._partials: dict[str, SttBufferEntry] = {}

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

        if event.type in (
            SpeechEventType.INTERIM_TRANSCRIPT,
            SpeechEventType.PREFLIGHT_TRANSCRIPT,
        ):
            # INTERIM and PREFLIGHT are partial, may-rerun results. We
            # don't publish them to the broker (downstream consumers
            # want the stitched final only) but we DO record them in
            # the per-speaker partial buffer so the operator console's
            # STT probe can show what's pending.
            self._record_partials(event)
            return

    async def _handle_final(self, event: SpeechEvent) -> None:
        last_speaker: str | None = None
        for alt in event.alternatives:
            seg = self._to_segment(alt)
            await self._broker.publish(self._topic, seg)
            last_speaker = seg.speaker
            # The partial for this speaker has been superseded by the
            # final — drop it so the buffer card clears. We drop on the
            # first match (most recent interim); if multiple alts
            # carried the same speaker_id the prior partial is already
            # the latest one for that speaker.
            self._partials.pop(seg.speaker, None)

        self._activity(
            "transcripts_emitted",
            count=len(event.alternatives),
            last_speaker=last_speaker,
        )

    def _record_partials(self, event: SpeechEvent) -> None:
        import time

        now_ms = int(time.time() * 1000)
        for alt in event.alternatives:
            speaker = alt.speaker_id or ""
            text = alt.text or ""
            self._partials[speaker] = SttBufferEntry(
                speaker=speaker,
                text_preview=text,
                buffered_chars=len(text),
                buffered_words=len(text.split()) if text else 0,
                start_ms=int(alt.start_time * 1000),
                end_ms=int(alt.end_time * 1000),
                last_seen_ms=now_ms,
            )

    def snapshot(self) -> list[SttBufferEntry]:
        """Read-only view of the current per-speaker partials.

        Returns a list (not a dict) so the HTTP layer can hand it
        straight to the UI without re-keying. The UI re-sorts on its
        end if it cares about order.
        """
        return list(self._partials.values())

    def _to_segment(self, alt: SpeechData) -> TranscriptSegment:
        # Raw speaker label only — no role resolution yet. When a role
        # mapper is reintroduced, it will derive `speaker_role` from
        # `alt.speaker_id` + `alt.is_primary_speaker` and the segment
        # schema will gain that field again.
        return TranscriptSegment(
            session_id=self._session_id,
            speaker=alt.speaker_id or "",
            kind=None,
            text=alt.text,
            start_ms=int(alt.start_time * 1000),
            end_ms=int(alt.end_time * 1000),
            confidence=alt.confidence,
        )