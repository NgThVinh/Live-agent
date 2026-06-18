"""Integration test for the batch STT wrapper via the pubsub pipeline.

End-to-end: feed AudioChunks through the broker -> SttWorker ->
BatchSttService (NoopVad + MockEngine) -> MockRoleMapper ->
emitted TranscriptSegments on `transcript.*`. Verifies the speaker
pass-through (`agent_01`) survives to the emitted segment with the
right `speaker_role=PRACTITIONER` after the role mapper.
"""

from __future__ import annotations

import asyncio
import base64

import pytest

from src.diarization import MockRoleMapper
from src.pubsub import MemoryBroker, topic_audio, topic_transcript
from src.schemas.audio import AudioChunk
from src.schemas.transcript import SpeakerRole, TranscriptSegment
from src.transcription.batch_stt import BatchSttService, MockEngine, NoopVad
from src.workers import SttWorker


def _pcm_bytes(duration_ms: int, sample_rate: int = 16000) -> bytes:
    """Return `duration_ms` of dummy PCM16 mono bytes (any non-zero data)."""
    n_samples = sample_rate * duration_ms // 1000
    return b"\x00\x01" * n_samples


@pytest.mark.asyncio
async def test_batch_stt_end_to_end_through_broker_with_practitioner_override() -> None:
    """Feed an AudioChunk through MemoryBroker + SttWorker + BatchSttService
    (NoopVad + MockEngine) + MockRoleMapper with practitioner override on
    `agent_01`. Verify the emitted segment has `speaker_role=PRACTITIONER`
    and the text from MockEngine's scripted responses.
    """
    session_id = "sess-int"
    speaker = "agent_01"

    # 1. Broker
    broker = MemoryBroker()
    await broker.start()

    # 2. Service: NoopVad (Trigger A never fires) + MockEngine (2 scripts).
    # max_buffer_ms=2000 so Trigger B fires after the 3rd 800ms chunk.
    # `is_complete=False` exercises the historical Trigger-B-always-partial
    # path so the test still sees TextStitcher.merge's no-overlap concat.
    svc = BatchSttService(
        sample_rate=16000,
        max_buffer_ms=2000,
        overlap_ms=500,
        silence_ms=500,
        vad=NoopVad(),
        engine=MockEngine(scripts=["hello world", "foo bar baz"], is_complete=False),
    )

    # 3. Role mapper: set per-session practitioner override for `agent_01`.
    mapper = MockRoleMapper()
    mapper.set_practitioner_label(session_id, speaker)

    # 4. Worker (note: the SttService protocol attribute on the worker
    # is named `stt`, not `stt_service`, per the frozen SttWorker
    # interface in src/workers/stt_worker.py).
    worker = SttWorker(broker, svc, mapper, session_id)
    worker.start()
    try:
        # Wait for the worker to register its audio subscription BEFORE we
        # publish; otherwise the first chunk is lost (same race-fix as
        # test_stt_diarization.py).
        await worker.wait_ready()

        # 5. Subscribe to the emitted transcript topic.
        async with broker.subscribe(topic_transcript(session_id)) as sub:
            # 6. Publish 5 x 800 ms chunks of audio (4000 ms total).
            # NoopVad never reports silence -> Trigger A never fires.
            # After 3 chunks the buffer hits 2000 ms -> Trigger B fires
            # -> MockEngine returns "hello world". After 2 more chunks
            # (retained 500 + 800 + 800 = 2100 ms) Trigger B fires again
            # -> MockEngine returns "foo bar baz". The final flush
            # emits a third segment from any remaining buffer.
            chunk_ms = 800
            chunk_pcm = _pcm_bytes(chunk_ms)
            chunk_audio_b64 = base64.b64encode(chunk_pcm).decode("ascii")

            async def feed() -> None:
                for seq in range(5):
                    await broker.publish(
                        topic_audio(session_id),
                        AudioChunk(
                            session_id=session_id,
                            speaker=speaker,
                            seq=seq,
                            audio_b64=chunk_audio_b64,
                            sample_rate=16000,
                            is_final=False,
                        ),
                    )
                    # Give the worker + engine a moment to process between
                    # chunks; MockEngine is sync-fast but the orchestrator
                    # awaits the engine call and we want each Trigger B
                    # to land on a fresh buffer state.
                    await asyncio.sleep(0.05)

            feed_task = asyncio.create_task(feed())

            # 7. Collect up to 4 segments. We expect at least 2 (the two
            # scripted responses) but allow a flush segment at the end.
            received: list[TranscriptSegment] = []
            for _ in range(4):
                try:
                    msg = await asyncio.wait_for(sub.get(), timeout=2.0)
                except TimeoutError:
                    break
                seg = TranscriptSegment.model_validate(msg) if isinstance(msg, dict) else msg
                received.append(seg)

            await feed_task
    finally:
        await worker.stop()
        await broker.stop()

    # 8. Assert: at least 2 segments received, with the right text + role.
    assert len(received) >= 2, f"expected >= 2 segments, got {len(received)}: {received}"
    first = received[0]
    assert first.text == "hello world"
    assert first.speaker == speaker
    assert first.speaker_role == SpeakerRole.PRACTITIONER
    assert first.session_id == session_id
    # Second segment: the second scripted response. The MockEngine's
    # second script is "foo bar baz" and TextStitcher will append it
    # after the previous "hello world" via the no-overlap path.
    second = received[1]
    assert second.text == "hello world foo bar baz"
    assert second.speaker == speaker
    assert second.speaker_role == SpeakerRole.PRACTITIONER
    assert second.session_id == session_id
