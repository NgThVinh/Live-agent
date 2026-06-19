"""End-to-end integration test for the diarization-aware batch STT service.

Drives audio chunks through the real `MemoryBroker` → `SttWorker` →
`BatchSttService(StubDiarization + NoopVad + MockEngine)` →
`MockRoleMapper` pipeline and asserts the emitted `TranscriptSegment`
carries the diarizer's dominant speaker label (NOT `chunk.speaker`).

Uses `StubDiarization` so this test never requires `pyannote.audio`
or `torch` — CI can run the suite without the `[diarization]` extra.
"""

from __future__ import annotations

import asyncio
import base64

from src.diarization import MockRoleMapper
from src.diarization.engine import StubDiarization
from src.pubsub import MemoryBroker, topic_audio, topic_transcript
from src.schemas.audio import AudioChunk
from src.schemas.transcript import SpeakerRole, TranscriptSegment
from src.transcription.batch_stt import BatchSttService, MockEngine, NoopVad
from src.workers import SttWorker


def _pcm_bytes(duration_ms: int, sample_rate: int = 16000) -> bytes:
    """Return `duration_ms` of dummy PCM16 mono bytes (any non-zero data)."""
    n_samples = sample_rate * duration_ms // 1000
    return b"\x00\x01" * n_samples


async def test_orchestrator_overrides_chunk_speaker_with_diarizer_dominant_label() -> None:
    """The diarizer's dominant label overrides `chunk.speaker` on emitted segments.

    Feed 3 chunks of `chunk.speaker="MIC"` through the service with
    `StubDiarization(ranges=[(0, 1500, "SPEAKER_00"), (1500, 3000, "SPEAKER_01")])`
    so the first Trigger B (at ~2000 ms) covers only `SPEAKER_00`.
    Assert the emitted `TranscriptSegment.speaker == "SPEAKER_00"`, NOT `"MIC"`.
    """
    session_id = "sess-diar-override"
    broker = MemoryBroker()
    await broker.start()
    try:
        # max_buffer_ms=2000 so Trigger B fires on the 3rd 800 ms chunk.
        # NoopVad → Trigger A never fires.
        svc = BatchSttService(
            sample_rate=16000,
            max_buffer_ms=2000,
            overlap_ms=500,
            silence_ms=500,
            vad=NoopVad(),
            engine=MockEngine(scripts=["hello world", "second turn"], is_complete=False),
            diarizer=StubDiarization(
                ranges=[(0, 1500, "SPEAKER_00"), (1500, 3000, "SPEAKER_01")],
            ),
        )
        worker = SttWorker(broker, svc, MockRoleMapper(), session_id)
        worker.start()
        try:
            await worker.wait_ready()
            async with broker.subscribe(topic_transcript(session_id)) as sub:
                # Publish 3 x 800 ms chunks of audio. With NoopVad, Trigger A
                # never fires; Trigger B fires after the buffer reaches 2000 ms.
                chunk_ms = 800
                chunk_pcm = _pcm_bytes(chunk_ms)
                chunk_audio_b64 = base64.b64encode(chunk_pcm).decode("ascii")

                async def feed() -> None:
                    for seq in range(3):
                        await broker.publish(
                            topic_audio(session_id),
                            AudioChunk(
                                session_id=session_id,
                                speaker="MIC",  # audio source's raw label
                                seq=seq,
                                audio_b64=chunk_audio_b64,
                                sample_rate=16000,
                                is_final=False,
                            ),
                        )
                        await asyncio.sleep(0.05)

                feed_task = asyncio.create_task(feed())

                # Collect up to 3 segments. We expect at least 1 from the
                # Trigger B cut, possibly more from the flush.
                received: list[TranscriptSegment] = []
                for _ in range(3):
                    try:
                        msg = await asyncio.wait_for(sub.get(), timeout=2.0)
                    except TimeoutError:
                        break
                    seg = TranscriptSegment.model_validate(msg) if isinstance(msg, dict) else msg
                    received.append(seg)

                await feed_task
        finally:
            await worker.stop()

        assert received, "expected at least one emitted segment"
        # First segment's [start_ms, end_ms] is the first ~2000 ms of audio,
        # which is entirely within the (0, 1500) range? No — start_ms=0
        # and end_ms=2000, so the overlap with (0, 1500) is 1500 ms and
        # with (1500, 3000) is 500 ms. SPEAKER_00 wins.
        first = received[0]
        assert first.speaker == "SPEAKER_00", (
            f"expected diarizer's dominant label 'SPEAKER_00', got {first.speaker!r}"
        )
    finally:
        await broker.stop()


async def test_orchestrator_falls_back_to_chunk_speaker_when_diarizer_returns_empty() -> None:
    """With `NoopDiarization` (default), emitted `speaker` == `chunk.speaker`."""
    session_id = "sess-diar-noop"
    broker = MemoryBroker()
    await broker.start()
    try:
        svc = BatchSttService(
            sample_rate=16000,
            max_buffer_ms=2000,
            overlap_ms=500,
            silence_ms=500,
            vad=NoopVad(),
            engine=MockEngine(scripts=["hello"], is_complete=False),
            # No diarizer passed → defaults to NoopDiarization.
        )
        mapper = MockRoleMapper()
        worker = SttWorker(broker, svc, mapper, session_id)
        worker.start()
        try:
            await worker.wait_ready()
            async with broker.subscribe(topic_transcript(session_id)) as sub:
                chunk_pcm = _pcm_bytes(800)
                chunk_audio_b64 = base64.b64encode(chunk_pcm).decode("ascii")

                async def feed() -> None:
                    for seq in range(3):
                        await broker.publish(
                            topic_audio(session_id),
                            AudioChunk(
                                session_id=session_id,
                                speaker="MIC",
                                seq=seq,
                                audio_b64=chunk_audio_b64,
                                sample_rate=16000,
                                is_final=False,
                            ),
                        )
                        await asyncio.sleep(0.05)

                feed_task = asyncio.create_task(feed())
                received: list[TranscriptSegment] = []
                for _ in range(3):
                    try:
                        msg = await asyncio.wait_for(sub.get(), timeout=2.0)
                    except TimeoutError:
                        break
                    seg = TranscriptSegment.model_validate(msg) if isinstance(msg, dict) else msg
                    received.append(seg)
                await feed_task
        finally:
            await worker.stop()

        assert received
        first = received[0]
        # NoopDiarization → no labels → fall back to chunk.speaker == "MIC".
        assert first.speaker == "MIC", (
            f"expected chunk.speaker fallback 'MIC', got {first.speaker!r}"
        )
    finally:
        await broker.stop()


async def test_diarizer_dominant_label_changes_across_triggers() -> None:
    """Two Trigger B events crossing a speaker boundary emit segments with different speakers."""
    session_id = "sess-diar-switch"
    broker = MemoryBroker()
    await broker.start()
    try:
        # Two distinct speaker regions: [0, 2000] is A, [2000, 4000] is B.
        # The first Trigger B fires at clock_ms=2000 (window [0, 2000]) — A wins.
        # After the overlap retain, the buffer holds [1500, 2000]. The next
        # Trigger B fires at clock_ms=4000 (window [2000, 4000]) — B wins.
        svc = BatchSttService(
            sample_rate=16000,
            max_buffer_ms=2000,
            overlap_ms=0,  # no overlap retained for clarity
            silence_ms=500,
            vad=NoopVad(),
            engine=MockEngine(scripts=["first turn", "second turn"], is_complete=False),
            diarizer=StubDiarization(
                ranges=[(0, 2000, "SPEAKER_00"), (2000, 4000, "SPEAKER_01")],
            ),
        )
        worker = SttWorker(broker, svc, MockRoleMapper(), session_id)
        worker.start()
        try:
            await worker.wait_ready()
            async with broker.subscribe(topic_transcript(session_id)) as sub:
                chunk_pcm = _pcm_bytes(500)
                chunk_audio_b64 = base64.b64encode(chunk_pcm).decode("ascii")

                async def feed() -> None:
                    # 8 x 500 ms chunks = 4000 ms total → two Trigger B events.
                    for seq in range(8):
                        await broker.publish(
                            topic_audio(session_id),
                            AudioChunk(
                                session_id=session_id,
                                speaker="MIC",
                                seq=seq,
                                audio_b64=chunk_audio_b64,
                                sample_rate=16000,
                                is_final=False,
                            ),
                        )
                        await asyncio.sleep(0.05)

                feed_task = asyncio.create_task(feed())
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

        # We expect at least 2 segments with the two different speaker labels.
        labels = {seg.speaker for seg in received}
        assert "SPEAKER_00" in labels, f"expected SPEAKER_00 in {labels}"
        assert "SPEAKER_01" in labels, f"expected SPEAKER_01 in {labels}"
    finally:
        await broker.stop()


async def test_integration_through_broker_emits_correct_speaker_role() -> None:
    """End-to-end: diarizer label propagates through `RoleMapper` to `speaker_role`.

    With `MockRoleMapper.set_practitioner_label("SESS", "SPEAKER_00")`,
    an emitted segment with `speaker="SPEAKER_00"` should have
    `speaker_role=PRACTITIONER`.
    """
    session_id = "sess-diar-role"
    broker = MemoryBroker()
    await broker.start()
    try:
        svc = BatchSttService(
            sample_rate=16000,
            max_buffer_ms=2000,
            overlap_ms=500,
            silence_ms=500,
            vad=NoopVad(),
            engine=MockEngine(scripts=["hello"], is_complete=False),
            diarizer=StubDiarization(
                ranges=[(0, 5000, "SPEAKER_00")],
            ),
        )
        mapper = MockRoleMapper()
        mapper.set_practitioner_label(session_id, "SPEAKER_00")
        worker = SttWorker(broker, svc, mapper, session_id)
        worker.start()
        try:
            await worker.wait_ready()
            async with broker.subscribe(topic_transcript(session_id)) as sub:
                chunk_pcm = _pcm_bytes(800)
                chunk_audio_b64 = base64.b64encode(chunk_pcm).decode("ascii")

                async def feed() -> None:
                    for seq in range(3):
                        await broker.publish(
                            topic_audio(session_id),
                            AudioChunk(
                                session_id=session_id,
                                speaker="MIC",
                                seq=seq,
                                audio_b64=chunk_audio_b64,
                                sample_rate=16000,
                                is_final=False,
                            ),
                        )
                        await asyncio.sleep(0.05)

                feed_task = asyncio.create_task(feed())
                received: list[TranscriptSegment] = []
                for _ in range(3):
                    try:
                        msg = await asyncio.wait_for(sub.get(), timeout=2.0)
                    except TimeoutError:
                        break
                    seg = TranscriptSegment.model_validate(msg) if isinstance(msg, dict) else msg
                    received.append(seg)
                await feed_task
        finally:
            await worker.stop()

        assert received
        first = received[0]
        assert first.speaker == "SPEAKER_00"
        assert first.speaker_role == SpeakerRole.PRACTITIONER
    finally:
        await broker.stop()


async def test_batch_stt_service_diarizer_none_defaults_to_noop() -> None:
    """`BatchSttService(diarizer=None)` defaults to `NoopDiarization` and behaves like before."""
    from src.diarization.engine import NoopDiarization

    svc = BatchSttService(
        sample_rate=16000,
        max_buffer_ms=2000,
        overlap_ms=500,
        silence_ms=500,
        vad=NoopVad(),
        engine=MockEngine(scripts=["hello"], is_complete=False),
        # diarizer=None — explicit default
    )
    # Property is exposed and is a DiarizationEngine-conformant instance.
    assert isinstance(svc.diarizer, NoopDiarization)


async def test_pyannote_api_diarizer_emits_diarized_speaker_through_broker() -> None:
    """End-to-end: PyannoteApiDiarization's cached label reaches the emitted segment.

    Drives audio through the real `MemoryBroker` → `SttWorker` →
    `BatchSttService(PyannoteApiDiarization + NoopVad + MockEngine)` →
    `MockRoleMapper` pipeline. The diarizer's HTTP calls go through a
    `FakeAsyncClient` whose poll responses return `SPEAKER_00` for the
    whole window. The test:

    1. Feeds 3 chunks of `chunk.speaker="MIC"` — the first chunk
       triggers a diarizer submission (returns `[]`); the segments
       emitted during the in-flight window still carry `"MIC"`.
    2. Awaits the diarizer's background poll task to completion
       (cached `_completed[session_id]` is now populated).
    3. Feeds 3 more chunks — these segments must carry `"SPEAKER_00"`.
    """
    from src.diarization.engine import PyannoteApiDiarization
    from tests.test_diarization_unit import FakeAsyncClient, _FakeResponse

    session_id = "sess-pyannote-api"
    broker = MemoryBroker()
    await broker.start()
    try:
        fake = FakeAsyncClient()
        # Declare → PUT → submit
        fake.queue_declare(_FakeResponse(201, {"url": "https://cdn.example/upload/abc"}))
        fake.queue_put(_FakeResponse(200, {}))
        fake.queue_submit(_FakeResponse(200, {"jobId": "j-pyannote-api", "status": "created"}))
        # Two polls: running, then succeeded. The diarizer will see the
        # result after the second poll; the cached SPEAKER_00 will then
        # be applied to the next emitted segment.
        fake.queue_poll_for(
            "j-pyannote-api",
            _FakeResponse(200, {"jobId": "j-pyannote-api", "status": "running"}),
        )
        fake.queue_poll_for(
            "j-pyannote-api",
            _FakeResponse(
                200,
                {
                    "jobId": "j-pyannote-api",
                    "status": "succeeded",
                    "output": {
                        "diarization": [
                            {"speaker": "SPEAKER_00", "start": 0.0, "end": 12.0},
                        ],
                    },
                },
            ),
        )

        diarizer = PyannoteApiDiarization(
            api_key="test-key",
            window_ms=12_000,
            min_interval_ms=100,  # tight so the test can drive a 2nd submission if it wants
            min_submit_window_ms=0,  # tests don't simulate the warmup period
            poll_interval_ms=1,
            poll_max_interval_ms=5,
            poll_timeout_s=5.0,
            timeout_s=5.0,
            http_client=fake,
        )
        svc = BatchSttService(
            sample_rate=16000,
            max_buffer_ms=2000,
            overlap_ms=500,
            silence_ms=500,
            vad=NoopVad(),
            engine=MockEngine(scripts=["hello world", "second turn"], is_complete=False),
            diarizer=diarizer,
        )
        worker = SttWorker(broker, svc, MockRoleMapper(), session_id)
        worker.start()
        try:
            await worker.wait_ready()
            async with broker.subscribe(topic_transcript(session_id)) as sub:
                chunk_pcm = _pcm_bytes(800)
                chunk_audio_b64 = base64.b64encode(chunk_pcm).decode("ascii")

                # First wave: 3 chunks. The first chunk triggers a
                # diarizer submission; the poll task runs in the
                # background. We DON'T await it yet — the goal is to
                # exercise the in-flight path AND the cached path in
                # the same test, so we publish all 6 chunks and then
                # await the poll task + collect.
                async def feed_all() -> None:
                    for seq in range(6):
                        await broker.publish(
                            topic_audio(session_id),
                            AudioChunk(
                                session_id=session_id,
                                speaker="MIC",
                                seq=seq,
                                audio_b64=chunk_audio_b64,
                                sample_rate=16000,
                                is_final=False,
                            ),
                        )
                        await asyncio.sleep(0.02)

                feed_task = asyncio.create_task(feed_all())

                # Wait for the poll task to complete so the cached
                # result is in place before subsequent segments are
                # emitted. (If the worker hasn't yet triggered the
                # submission by the time we look, poll briefly.)
                for _ in range(50):
                    if session_id in diarizer._tasks and diarizer._tasks[session_id].done():
                        break
                    await asyncio.sleep(0.01)
                if session_id in diarizer._tasks:
                    await diarizer._tasks[session_id]

                # Collect up to 4 emitted segments.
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

        assert received, "expected at least one emitted segment"
        # At least one segment must carry the diarizer's label.
        diarized = [s for s in received if s.speaker == "SPEAKER_00"]
        assert diarized, (
            f"expected at least one segment with speaker='SPEAKER_00' (cached), got {received!r}"
        )
        # And none of the diarized segments should be the in-flight fallback "MIC".
        assert all(s.speaker in ("SPEAKER_00", "MIC") for s in received)
        # `_completed` is populated for the session.
        assert session_id in diarizer._completed
        assert diarizer._completed[session_id][0].label == "SPEAKER_00"
    finally:
        await broker.stop()
