"""Tests for `STTEventAdapter` — converts LiveKit `SpeechEvent`s into
`TranscriptSegment`s published to the broker.

The adapter is the bridge between the LiveKit STT pipeline and our
existing pub/sub pipeline. We test:
  - FINAL_TRANSCRIPT → broker receives one `TranscriptSegment` per alternative
  - INTERIM_TRANSCRIPT / PREFLIGHT_TRANSCRIPT → silently dropped
  - START_OF_SPEECH / END_OF_SPEECH → `activity_recorder` callback fired
  - RECOGNITION_USAGE → `activity_recorder` fired with `audio_duration`

The test uses a fake async-iterable stand-in for `RecognizeStream` rather
than mocking the class — iteration semantics are all we depend on.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import pytest
from livekit.agents.language import LanguageCode
from livekit.agents.stt import (
    RecognitionUsage,
    SpeechData,
    SpeechEvent,
    SpeechEventType,
)

from src.pubsub import MemoryBroker, topic_transcript


@dataclass
class _FakeRecognizeStream:
    """Async-iterable that yields the given events then stops.

    `RecognizeStream` is an async iterator (see
    `livekit.agents.stt.stt.RecognizeStream.__aiter__`); the adapter only
    needs to consume events one at a time. We avoid pulling in the full
    LiveKit room machinery.
    """

    events: list[SpeechEvent] = field(default_factory=list)
    closed: bool = False

    def __aiter__(self) -> AsyncIterator[SpeechEvent]:
        return self

    async def __anext__(self) -> SpeechEvent:
        if self.closed or not self.events:
            raise StopAsyncIteration
        return self.events.pop(0)


@dataclass
class _ActivityRecorder:
    """Captures all `record_activity` calls in order."""

    calls: list[tuple[str, dict]] = field(default_factory=list)

    def __call__(self, counter: str, **extras: object) -> None:
        self.calls.append((counter, dict(extras)))


def _make_event(
    type_: SpeechEventType,
    *,
    text: str = "hi",
    speaker_id: str | None = "SPEAKER_00",
    is_primary: bool | None = True,
    start_time: float = 0.0,
    end_time: float = 0.6,
    confidence: float = 0.95,
    audio_duration: float = 0.0,
) -> SpeechEvent:
    alts: list[SpeechData] = []
    if type_ in (
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.INTERIM_TRANSCRIPT,
        SpeechEventType.PREFLIGHT_TRANSCRIPT,
    ):
        alts = [
            SpeechData(
                language=LanguageCode("en"),
                text=text,
                start_time=start_time,
                end_time=end_time,
                confidence=confidence,
                speaker_id=speaker_id,
                is_primary_speaker=is_primary,
            )
        ]
    usage = (
        RecognitionUsage(audio_duration=audio_duration) if audio_duration else None
    )
    return SpeechEvent(
        type=type_,
        request_id="req-1",
        alternatives=alts,
        recognition_usage=usage,
    )


async def test_final_transcript_publishes_one_segment_per_alternative() -> None:
    """Raw `speaker_id` flows through; text/start/end/confidence too."""
    from src.transcription.event_adapter import STTEventAdapter

    stream = _FakeRecognizeStream(
        events=[
            _make_event(
                SpeechEventType.FINAL_TRANSCRIPT,
                text="hello doctor",
                speaker_id="SPEAKER_00",
                is_primary=True,
                start_time=1.2,
                end_time=2.4,
                confidence=0.93,
            ),
        ],
    )
    broker = MemoryBroker()
    await broker.start()
    activity = _ActivityRecorder()
    adapter = STTEventAdapter(
        "s1",
        recognize_stream=stream,  # type: ignore[arg-type]
        broker=broker,
        activity_recorder=activity,
    )

    # Use `async with` so the subscription is actually registered before
    # we drive the adapter.
    async with broker.subscribe(topic_transcript("s1")) as sub:
        await adapter.run()
        # `sub.get()` waits for a message and returns it. We expect exactly 1.
        seg = await sub.get(timeout=1.0)

    assert seg.session_id == "s1"
    assert seg.speaker == "SPEAKER_00"
    assert seg.text == "hello doctor"
    assert seg.start_ms == 1200
    assert seg.end_ms == 2400
    assert seg.confidence == 0.93
    assert seg.kind is None  # broker-path contract — no kind marker
    await broker.stop()


async def test_non_primary_speaker_label_passes_through() -> None:
    """Raw `speaker_id` is surfaced verbatim — no role mapping yet."""
    from src.transcription.event_adapter import STTEventAdapter

    stream = _FakeRecognizeStream(
        events=[
            _make_event(
                SpeechEventType.FINAL_TRANSCRIPT,
                text="take two aspirin",
                speaker_id="SPEAKER_01",
                is_primary=False,
            ),
        ],
    )
    broker = MemoryBroker()
    await broker.start()
    activity = _ActivityRecorder()
    adapter = STTEventAdapter(
        "s1",
        recognize_stream=stream,  # type: ignore[arg-type]
        broker=broker,
        activity_recorder=activity,
    )

    async with broker.subscribe(topic_transcript("s1")) as sub:
        await adapter.run()
        seg = await sub.get(timeout=1.0)

    assert seg.speaker == "SPEAKER_01"
    await broker.stop()


async def test_interim_transcript_is_dropped() -> None:
    """INTERIM_TRANSCRIPT events must not reach the broker — they
    represent partial, potentially-rerunning results from the STT."""
    from src.transcription.event_adapter import STTEventAdapter

    stream = _FakeRecognizeStream(
        events=[
            _make_event(
                SpeechEventType.INTERIM_TRANSCRIPT,
                text="partial result",
            ),
        ],
    )
    broker = MemoryBroker()
    await broker.start()
    activity = _ActivityRecorder()
    adapter = STTEventAdapter(
        "s1",
        recognize_stream=stream,  # type: ignore[arg-type]
        broker=broker,
        activity_recorder=activity,
    )

    async with broker.subscribe(topic_transcript("s1")) as sub:
        await adapter.run()
        # If anything was published we'd get it; instead, expect timeout.
        with pytest.raises(asyncio.TimeoutError):
            await sub.get(timeout=0.05)

    await broker.stop()


async def test_interim_transcript_is_recorded_in_partial_buffer() -> None:
    """INTERIM_TRANSCRIPT must not hit the broker, but the operator
    console's `/stt-buffer` endpoint reads its text preview from
    `adapter.snapshot()`. Confirm one interim lands one entry."""
    from src.transcription.event_adapter import STTEventAdapter

    stream = _FakeRecognizeStream(
        events=[
            _make_event(
                SpeechEventType.INTERIM_TRANSCRIPT,
                text="how are you",
                speaker_id="SPEAKER_00",
                start_time=0.5,
                end_time=1.2,
            ),
        ],
    )
    broker = MemoryBroker()
    await broker.start()
    activity = _ActivityRecorder()
    adapter = STTEventAdapter(
        "s1",
        recognize_stream=stream,  # type: ignore[arg-type]
        broker=broker,
        activity_recorder=activity,
    )

    await adapter.run()
    snap = adapter.snapshot()
    assert len(snap) == 1
    entry = snap[0]
    assert entry.speaker == "SPEAKER_00"
    assert entry.text_preview == "how are you"
    assert entry.buffered_chars == len("how are you")
    assert entry.buffered_words == 3
    assert entry.start_ms == 500
    assert entry.end_ms == 1200
    assert entry.last_seen_ms > 0
    await broker.stop()


async def test_subsequent_interim_overwrites_prior_for_same_speaker() -> None:
    """The latest interim for a speaker is what the inspector should
    show — older partials for that speaker get overwritten."""
    from src.transcription.event_adapter import STTEventAdapter

    stream = _FakeRecognizeStream(
        events=[
            _make_event(
                SpeechEventType.INTERIM_TRANSCRIPT,
                text="how are",
                speaker_id="SPEAKER_00",
            ),
            _make_event(
                SpeechEventType.INTERIM_TRANSCRIPT,
                text="how are you feeling",
                speaker_id="SPEAKER_00",
            ),
        ],
    )
    broker = MemoryBroker()
    await broker.start()
    activity = _ActivityRecorder()
    adapter = STTEventAdapter(
        "s1",
        recognize_stream=stream,  # type: ignore[arg-type]
        broker=broker,
        activity_recorder=activity,
    )

    await adapter.run()
    snap = adapter.snapshot()
    assert len(snap) == 1
    assert snap[0].text_preview == "how are you feeling"
    assert snap[0].buffered_words == 4
    await broker.stop()


async def test_interim_for_two_speakers_kept_separately() -> None:
    """Two speakers' partials are independent — neither clobbers the other."""
    from src.transcription.event_adapter import STTEventAdapter

    stream = _FakeRecognizeStream(
        events=[
            _make_event(
                SpeechEventType.INTERIM_TRANSCRIPT,
                text="I've had a headache",
                speaker_id="SPEAKER_00",
            ),
            _make_event(
                SpeechEventType.INTERIM_TRANSCRIPT,
                text="how long has it",
                speaker_id="SPEAKER_01",
            ),
        ],
    )
    broker = MemoryBroker()
    await broker.start()
    activity = _ActivityRecorder()
    adapter = STTEventAdapter(
        "s1",
        recognize_stream=stream,  # type: ignore[arg-type]
        broker=broker,
        activity_recorder=activity,
    )

    await adapter.run()
    snap = {e.speaker: e for e in adapter.snapshot()}
    assert set(snap) == {"SPEAKER_00", "SPEAKER_01"}
    assert snap["SPEAKER_00"].text_preview == "I've had a headache"
    assert snap["SPEAKER_01"].text_preview == "how long has it"
    await broker.stop()


async def test_final_transcript_clears_partial_for_same_speaker() -> None:
    """On FINAL_TRANSCRIPT the partial for that speaker is dropped —
    the inspector card should clear."""
    from src.transcription.event_adapter import STTEventAdapter

    stream = _FakeRecognizeStream(
        events=[
            _make_event(
                SpeechEventType.INTERIM_TRANSCRIPT,
                text="I've had a headache",
                speaker_id="SPEAKER_00",
            ),
            _make_event(
                SpeechEventType.FINAL_TRANSCRIPT,
                text="I've had a headache for three days.",
                speaker_id="SPEAKER_00",
            ),
        ],
    )
    broker = MemoryBroker()
    await broker.start()
    activity = _ActivityRecorder()
    adapter = STTEventAdapter(
        "s1",
        recognize_stream=stream,  # type: ignore[arg-type]
        broker=broker,
        activity_recorder=activity,
    )

    await adapter.run()
    # The interim for SPEAKER_00 is gone — the final has stitched it.
    assert adapter.snapshot() == []
    await broker.stop()


async def test_start_of_speech_records_activity() -> None:
    """VAD onset is a meaningful signal — record it for the dashboard."""
    from src.transcription.event_adapter import STTEventAdapter

    stream = _FakeRecognizeStream(
        events=[_make_event(SpeechEventType.START_OF_SPEECH)],
    )
    broker = MemoryBroker()
    await broker.start()
    activity = _ActivityRecorder()
    adapter = STTEventAdapter(
        "s1",
        recognize_stream=stream,  # type: ignore[arg-type]
        broker=broker,
        activity_recorder=activity,
    )

    await adapter.run()

    assert ("vad_speech_start", {}) in activity.calls
    await broker.stop()


async def test_end_of_speech_records_activity() -> None:
    """VAD offset mirrors START_OF_SPEECH — record it for the dashboard."""
    from src.transcription.event_adapter import STTEventAdapter

    stream = _FakeRecognizeStream(
        events=[_make_event(SpeechEventType.END_OF_SPEECH)],
    )
    broker = MemoryBroker()
    await broker.start()
    activity = _ActivityRecorder()
    adapter = STTEventAdapter(
        "s1",
        recognize_stream=stream,  # type: ignore[arg-type]
        broker=broker,
        activity_recorder=activity,
    )

    await adapter.run()

    assert ("vad_speech_end", {}) in activity.calls
    await broker.stop()


async def test_recognition_usage_records_audio_duration() -> None:
    """RECOGNITION_USAGE events carry audio-seconds; record for billing/dash."""
    from src.transcription.event_adapter import STTEventAdapter

    stream = _FakeRecognizeStream(
        events=[
            _make_event(
                SpeechEventType.RECOGNITION_USAGE, audio_duration=12.5
            ),
        ],
    )
    broker = MemoryBroker()
    await broker.start()
    activity = _ActivityRecorder()
    adapter = STTEventAdapter(
        "s1",
        recognize_stream=stream,  # type: ignore[arg-type]
        broker=broker,
        activity_recorder=activity,
    )

    await adapter.run()

    assert activity.calls == [("stt_usage", {"audio_duration": 12.5})]
    await broker.stop()


async def test_recognize_stream_eof_exits_cleanly() -> None:
    """When the stream yields nothing, `run()` returns without error."""
    from src.transcription.event_adapter import STTEventAdapter

    stream = _FakeRecognizeStream(events=[])
    broker = MemoryBroker()
    await broker.start()
    activity = _ActivityRecorder()
    adapter = STTEventAdapter(
        "s1",
        recognize_stream=stream,  # type: ignore[arg-type]
        broker=broker,
        activity_recorder=activity,
    )

    # Should not raise
    await adapter.run()
    assert activity.calls == []
    await broker.stop()