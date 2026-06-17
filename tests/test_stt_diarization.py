"""End-to-end test: audio → STT → role mapping → transcript topic.

Verifies that the STT worker applies the RoleMapper to every segment
before publishing it, so downstream consumers (copilot, memory,
egress) see the resolved SpeakerRole instead of the raw diarization
label.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from src.diarization import MockRoleMapper
from src.pubsub import MemoryBroker, topic_transcript
from src.schemas.audio import AudioChunk
from src.schemas.transcript import SpeakerRole, TranscriptSegment
from src.transcription import MockSttService
from src.workers import SttWorker


async def _chunks(turns: int, chunks_per_turn: int = 1) -> AsyncIterator[AudioChunk]:
    """Push `turns` final audio chunks. The mock STT will emit one final
    segment per chunk and consume one dialogue line per is_final=True."""
    for i in range(turns):
        yield AudioChunk(
            session_id="s1",
            speaker="SPEAKER_00",  # raw label, like a real STT
            seq=i,
            audio_b64="AAAA",
            is_final=True,
        )


@pytest.mark.asyncio
async def test_stt_worker_applies_role_mapping():
    broker = MemoryBroker()
    stt = MockSttService(chunk_duration_ms=1, emit_partials=False)
    mapper = MockRoleMapper()
    mapper.set_practitioner_label("s1", "SPEAKER_00")  # user is the practitioner

    await broker.start()
    worker = SttWorker(broker, stt, mapper, "s1")
    worker.start()
    try:
        await worker.wait_ready()
        async with broker.subscribe(topic_transcript("s1")) as sub:
            from src.pubsub import topic_audio

            async def feed() -> None:
                for i in range(4):
                    await broker.publish(
                        topic_audio("s1"),
                        AudioChunk(
                            session_id="s1",
                            speaker="SPEAKER_00",  # ignored by mock STT
                            seq=i,
                            audio_b64="AAAA",
                            is_final=True,
                        ),
                    )

            feed_task = asyncio.create_task(feed())

            seen_roles: list[SpeakerRole] = []
            seen_speakers: list[str] = []
            for _ in range(4):
                msg = await asyncio.wait_for(sub.get(), timeout=5.0)
                seg = (
                    TranscriptSegment.model_validate(msg)
                    if isinstance(msg, dict)
                    else msg
                )
                seen_roles.append(seg.speaker_role)
                seen_speakers.append(seg.speaker)

            await feed_task

        # The mock STT script alternates between two raw labels
        # (SPEAKER_00 = doctor line, SPEAKER_01 = patient line). With
        # the user override, SPEAKER_00 → practitioner and every
        # other label → patient.
        assert seen_speakers[:2] == ["SPEAKER_00", "SPEAKER_01"]
        assert seen_roles == [
            SpeakerRole.PRACTITIONER,
            SpeakerRole.PATIENT,
            SpeakerRole.PRACTITIONER,
            SpeakerRole.PATIENT,
        ]
    finally:
        await worker.stop()
        await broker.stop()


@pytest.mark.asyncio
async def test_stt_worker_falls_back_to_heuristic_without_override():
    """Without an explicit override, raw Deepgram-style labels that
    don't contain role keywords fall through to OTHER."""
    broker = MemoryBroker()
    stt = MockSttService(chunk_duration_ms=1, emit_partials=False)
    mapper = MockRoleMapper()  # no set_practitioner_label call

    await broker.start()
    worker = SttWorker(broker, stt, mapper, "s1")
    worker.start()
    try:
        await worker.wait_ready()
        async with broker.subscribe(topic_transcript("s1")) as sub:
            from src.pubsub import topic_audio

            async def feed() -> None:
                for i in range(2):
                    await broker.publish(
                        topic_audio("s1"),
                        AudioChunk(
                            session_id="s1",
                            speaker="SPEAKER_00",
                            seq=i,
                            audio_b64="AAAA",
                            is_final=True,
                        ),
                    )

            feed_task = asyncio.create_task(feed())

            seen: list[TranscriptSegment] = []
            for _ in range(2):
                msg = await asyncio.wait_for(sub.get(), timeout=5.0)
                seen.append(
                    TranscriptSegment.model_validate(msg)
                    if isinstance(msg, dict)
                    else msg
                )
            await feed_task

        # Mock STT emits raw SPEAKER_00 / SPEAKER_01; without an
        # override the heuristic puts them both in OTHER.
        assert all(seg.speaker_role == SpeakerRole.OTHER for seg in seen)
    finally:
        await worker.stop()
        await broker.stop()


@pytest.mark.asyncio
async def test_ingress_loses_no_chunks_after_wait_ready():
    """Regression test for the first-chunk race in the real audio ingress.

    `SttWorker` registers its subscription on `audio_stream.<sid>` from
    inside its `run()` coroutine. A caller that starts the worker and
    immediately publishes the first chunk can lose that chunk if the
    subscription hasn't been registered yet. The mock STT happened to
    be forgiving about this; a real engine (Deepgram) makes the race
    very visible — every first chunk of every session gets lost.

    The fix (in `src/api/v1/ingress.py` and `test_push.py`) is to
    `await worker.wait_ready()` between starting the worker and the
    first publish. This test asserts the first chunk survives when
    callers use that barrier.

    The pattern: start the worker, immediately subscribe to the
    transcript topic, then publish one chunk. With `wait_ready()` the
    subscription is in place before the publish lands, so the segment
    must arrive. We assert exactly one segment, not zero (which would
    indicate a lost chunk).
    """
    broker = MemoryBroker()
    stt = MockSttService(chunk_duration_ms=1, emit_partials=False)
    mapper = MockRoleMapper()

    await broker.start()
    worker = SttWorker(broker, stt, mapper, "s1")
    worker.start()
    try:
        # The race-fix: wait for the worker's subscription to register
        # BEFORE we publish. Without this, the first publish can land
        # before the subscription exists, and the segment is dropped.
        await worker.wait_ready()

        async with broker.subscribe(topic_transcript("s1")) as sub:
            from src.pubsub import topic_audio

            # Publish exactly one chunk. With `wait_ready()` the
            # subscription is in place when the publish lands; the
            # segment must reach us.
            await broker.publish(
                topic_audio("s1"),
                AudioChunk(
                    session_id="s1",
                    speaker="SPEAKER_00",
                    seq=0,
                    audio_b64="AAAA",
                    is_final=True,
                ),
            )

            msg = await asyncio.wait_for(sub.get(), timeout=2.0)
            seg = (
                TranscriptSegment.model_validate(msg)
                if isinstance(msg, dict)
                else msg
            )
            assert seg.session_id == "s1"
            assert seg.kind == "final"
    finally:
        await worker.stop()
        await broker.stop()
