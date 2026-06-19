"""Unit tests for the SttWorker + SpeakerTurnBuffer integration.

These tests assert that `SttWorker` now owns a per-session
`SpeakerTurnBuffer` and only publishes to `topic_transcript.*` when
the buffer emits a `SpeakerTurn` (i.e., on a `kind="final"` segment
from the backend). The published `TranscriptSegment` has NO `kind`
marker and NO `is_final` flag — the broker contract guarantees every
published segment is the final stitched turn for its `(session_id,
speaker)` window.

The tests use a stub `SttService` that yields one segment per audio
chunk (matching the four-rule STT contract), and a `MemoryBroker` to
capture what the worker publishes.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator
from typing import Any

import pytest

from src.diarization import MockRoleMapper
from src.pubsub import MemoryBroker, topic_audio, topic_transcript
from src.schemas.audio import AudioChunk
from src.schemas.transcript import SpeakerRole, TranscriptSegment
from src.transcription import SpeakerTurnBuffer, SttService
from src.workers import SttWorker


# --------------------------------------------------------------------- #
# Helpers                                                               #
# --------------------------------------------------------------------- #


class _ScriptedSttService(SttService):
    """Stub `SttService` that yields scripted segments per chunk arrival.

    The broker has no end-of-stream signal, so the worker can only
    observe chunks arriving — `async for chunk in chunks` blocks
    forever if the consumer doesn't do anything else.

    This stub yields exactly ONE segment per consumed chunk, drawing
    from the front of `segments`. When `segments` is exhausted, it
    keeps consuming chunks without yielding anything (the test
    stops the worker via `worker.stop()` after the broker has
    received the expected transcript). This mirrors the real STT
    contract: one segment per chunk, `kind="final"` only on endpoint.
    """

    def __init__(self, segments: list[TranscriptSegment]) -> None:
        self._segments = list(segments)
        self.calls = 0

    async def transcribe(  # type: ignore[override]
        self,
        session_id: str,
        chunks: AsyncIterator[AudioChunk],
    ) -> AsyncIterator[TranscriptSegment]:
        self.calls += 1
        idx = 0
        async for _chunk in chunks:
            if idx >= len(self._segments):
                # No more scripted segments; keep draining so the
                # worker's audio subscription doesn't get stuck. The
                # test calls `worker.stop()` to end the run.
                continue
            seg = self._segments[idx]
            idx += 1
            yield seg


def _audio_chunks(*, n: int = 3, speaker: str = "agent") -> AsyncIterator[AudioChunk]:
    """`n` small audio chunks; only the LAST one is `is_final=True`."""

    async def gen() -> AsyncIterator[AudioChunk]:
        for i in range(n):
            yield AudioChunk(
                session_id="s1",
                speaker=speaker,
                seq=i,
                audio_b64=base64.b64encode(b"\x00\x00" * 100).decode("ascii"),
                sample_rate=16_000,
                is_final=(i == n - 1),
            )

    return gen()


async def _publish_audio_chunks(
    broker: MemoryBroker, session_id: str, chunks: AsyncIterator[AudioChunk]
) -> None:
    async for chunk in chunks:
        await broker.publish(topic_audio(session_id), chunk)
        # Yield so the worker has a chance to consume before the next
        # publish lands (avoids race where multiple chunks pile up
        # before the worker's pump task drains them).
        await asyncio.sleep(0)


async def _drain_transcripts(
    broker: MemoryBroker, session_id: str, *, n: int = 1, timeout_s: float = 5.0
) -> list[TranscriptSegment]:
    """Subscribe to `topic_transcript.<sid>` and read exactly `n` segments."""
    out: list[TranscriptSegment] = []
    async with broker.subscribe(topic_transcript(session_id)) as sub:
        for _ in range(n):
            msg = await asyncio.wait_for(sub.get(), timeout=timeout_s)
            seg = (
                TranscriptSegment.model_validate(msg)
                if isinstance(msg, dict)
                else msg
            )
            out.append(seg)
    return out


async def _setup_worker(
    *,
    segments: list[TranscriptSegment],
    session_id: str = "s1",
) -> tuple[MemoryBroker, SttWorker, MockRoleMapper, _ScriptedSttService]:
    broker = MemoryBroker()
    await broker.start()
    role_mapper = MockRoleMapper()
    stt = _ScriptedSttService(segments)
    worker = SttWorker(broker, stt, role_mapper, session_id)
    return broker, worker, role_mapper, stt


# --------------------------------------------------------------------- #
# Tests                                                                 #
# --------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_stt_worker_publishes_only_on_final_no_partials_on_broker() -> None:
    """3 partials + 1 final → broker receives exactly ONE segment (with
    the stitched turn text and NO `kind` field set), not 4. The partials
    are absorbed in-process by the buffer and never reach the broker.
    """
    segments = [
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            kind="partial",
            text="patient reports chest pain",
            start_ms=0,
            end_ms=2000,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            kind="partial",
            text="patient reports chest pain radiating",
            start_ms=2000,
            end_ms=3000,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            kind="partial",
            text="patient reports chest pain radiating to the left arm",
            start_ms=3000,
            end_ms=4000,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            kind="final",
            text="patient reports chest pain radiating to the left arm",
            start_ms=0,
            end_ms=4000,
        ),
    ]
    broker, worker, _, _ = await _setup_worker(segments=segments)
    try:
        worker.start()
        await worker.wait_ready()

        # 4 audio chunks → 4 segments emitted by the stub STT
        feed_task = asyncio.create_task(
            _publish_audio_chunks(broker, "s1", _audio_chunks(n=4))
        )

        # We expect exactly ONE transcript segment on the broker.
        out = await _drain_transcripts(broker, "s1", n=1)
        # Stop feeding so the worker's pump can wind down.
        await feed_task

        assert len(out) == 1
        seg = out[0]
        # Broker contract: `kind` is NOT set on the published segment.
        assert seg.kind is None, f"expected kind is None, got {seg.kind!r}"
        # Stitched via TextStitcher.merge — final merge with same text is idempotent.
        assert seg.text == "patient reports chest pain radiating to the left arm"
    finally:
        await worker.stop()
        await broker.stop()


@pytest.mark.asyncio
async def test_stt_worker_segment_on_broker_carries_stitched_turn_text() -> None:
    """Drive partials that DON'T already contain the final's full text,
    then a final with the authoritative complete utterance. Assert the
    single published segment's `text` is the stitched (merged) version
    — the buffer's `TextStitcher.merge()` ran before publish."""
    segments = [
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            kind="partial",
            text="patient reports chest pain",
            start_ms=0,
            end_ms=2000,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            kind="final",
            text="patient reports chest pain radiating to the left arm",
            start_ms=0,
            end_ms=3000,
        ),
    ]
    broker, worker, _, _ = await _setup_worker(segments=segments)
    try:
        worker.start()
        await worker.wait_ready()
        feed_task = asyncio.create_task(
            _publish_audio_chunks(broker, "s1", _audio_chunks(n=2))
        )

        out = await _drain_transcripts(broker, "s1", n=1)
        await feed_task

        assert len(out) == 1
        seg = out[0]
        # Stitched via TextStitcher.merge("patient reports chest pain",
        # "patient reports chest pain radiating to the left arm") —
        # word-prefix overlap detected; result is the longer hypothesis.
        assert seg.text == "patient reports chest pain radiating to the left arm"
        # Broker contract: `kind` is NOT set.
        assert seg.kind is None
    finally:
        await worker.stop()
        await broker.stop()


@pytest.mark.asyncio
async def test_stt_worker_two_speakers_emit_two_segments() -> None:
    """Alternate speaker00 partials + speaker01 partials + speaker00
    final + speaker01 final. The broker receives exactly TWO stitched
    segments with the right `speaker` labels, in arrival order. Both
    segments have `kind is None`."""
    segments = [
        TranscriptSegment(
            session_id="s1",
            speaker="speaker00",
            kind="partial",
            text="hello",
            start_ms=0,
            end_ms=100,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="speaker01",
            kind="partial",
            text="hi",
            start_ms=100,
            end_ms=200,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="speaker00",
            kind="partial",
            text="hello there",
            start_ms=200,
            end_ms=300,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="speaker01",
            kind="partial",
            text="hi back",
            start_ms=300,
            end_ms=400,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="speaker00",
            kind="final",
            text="hello there",
            start_ms=0,
            end_ms=400,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="speaker01",
            kind="final",
            text="hi back",
            start_ms=100,
            end_ms=500,
        ),
    ]
    broker, worker, _, _ = await _setup_worker(segments=segments)
    try:
        worker.start()
        await worker.wait_ready()
        feed_task = asyncio.create_task(
            _publish_audio_chunks(broker, "s1", _audio_chunks(n=6))
        )

        out = await _drain_transcripts(broker, "s1", n=2)
        await feed_task

        assert len(out) == 2
        # First segment: speaker00's turn.
        assert out[0].speaker == "speaker00"
        assert out[0].text == "hello there"
        assert out[0].kind is None
        # Second segment: speaker01's turn.
        assert out[1].speaker == "speaker01"
        assert out[1].text == "hi back"
        assert out[1].kind is None
    finally:
        await worker.stop()
        await broker.stop()


@pytest.mark.asyncio
async def test_stt_worker_flushes_pending_partials_on_session_end() -> None:
    """Drive 3 partials (no final). After `worker.stop()`, the worker
    calls `flush_session()` and publishes one stitched segment with
    the accumulated text. The published segment has `kind is None`.

    The subscription is opened BEFORE `worker.stop()` so the
    session-end publish lands on it. """
    segments = [
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            kind="partial",
            text="hello",
            start_ms=0,
            end_ms=100,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            kind="partial",
            text="hello there",
            start_ms=100,
            end_ms=200,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            kind="partial",
            text="hello there friend",
            start_ms=200,
            end_ms=300,
        ),
    ]
    broker, worker, _, _ = await _setup_worker(segments=segments)
    try:
        worker.start()
        await worker.wait_ready()
        feed_task = asyncio.create_task(
            _publish_audio_chunks(broker, "s1", _audio_chunks(n=3))
        )
        # Yield so all 3 chunks are consumed and partials buffered.
        await asyncio.sleep(0.3)

        async with broker.subscribe(topic_transcript("s1")) as sub:
            # Window 1: during partial-window, expect ZERO publishes.
            try:
                msg = await asyncio.wait_for(sub.get(), timeout=0.3)
                raise AssertionError(
                    f"expected no publish during partial-window, got {msg!r}"
                )
            except asyncio.TimeoutError:
                pass

            # Stop the worker — `run()`'s finally block flushes the
            # pending partial via `flush_session()` and publishes.
            await worker.stop()
            await feed_task

            # Window 2: session-end flush publish.
            msg = await asyncio.wait_for(sub.get(), timeout=3.0)
            seg = (
                TranscriptSegment.model_validate(msg)
                if isinstance(msg, dict)
                else msg
            )
            assert seg.text == "hello there friend"
            assert seg.kind is None
    finally:
        await broker.stop()


@pytest.mark.asyncio
async def test_stt_worker_no_publish_when_buffer_returns_none() -> None:
    """A single partial produces ZERO segments on the broker while the
    worker is consuming — the buffer is buffering, not emitting. After
    `worker.stop()`, the session-end flush publishes the accumulated
    partial as ONE stitched segment (not zero).

    Note: the subscription is created BEFORE stopping the worker so
    the session-end publish lands on it (MemoryBroker is in-process
    and doesn't persist messages)."""
    segments = [
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            kind="partial",
            text="hello",
            start_ms=0,
            end_ms=100,
        ),
    ]
    broker, worker, _, _ = await _setup_worker(segments=segments)
    try:
        worker.start()
        await worker.wait_ready()
        feed_task = asyncio.create_task(
            _publish_audio_chunks(broker, "s1", _audio_chunks(n=1))
        )
        # Yield to let the audio chunk be consumed and the partial
        # be fed into the buffer.
        await asyncio.sleep(0.2)

        # Subscribe FIRST so we don't miss the session-end publish.
        async with broker.subscribe(topic_transcript("s1")) as sub:
            # Window 1: during partial consumption, expect ZERO publishes.
            try:
                msg = await asyncio.wait_for(sub.get(), timeout=0.5)
                raise AssertionError(
                    f"expected no publish during partial-window, got {msg!r}"
                )
            except asyncio.TimeoutError:
                pass

            # Stop the worker; the session-end flush publishes ONE.
            await worker.stop()
            await feed_task

            # Window 2: the session-end flush publish is captured here.
            out: list[TranscriptSegment] = []
            msg = await asyncio.wait_for(sub.get(), timeout=3.0)
            seg = (
                TranscriptSegment.model_validate(msg)
                if isinstance(msg, dict)
                else msg
            )
            out.append(seg)
            assert len(out) == 1
            assert out[0].text == "hello"
            assert out[0].kind is None
    finally:
        await broker.stop()


class _IdentityThenSwitchMapper:
    """Test-only `RoleMapper` that returns PRACTITIONER for the first
    `switch_after` calls and PATIENT for subsequent calls.

    The `SttWorker.run()` loop calls `map_role()` once per yielded
    `TranscriptSegment` (whether partial or final). With 2 segments
    (1 partial + 1 final), the mapper is called twice; we set
    `switch_after=1` so the second call (the final) flips to PATIENT.
    """

    def __init__(self, switch_after: int = 1) -> None:
        self._calls = 0
        self._switch_after = switch_after

    def map_role(self, session_id: str, speaker: str) -> SpeakerRole:
        self._calls += 1
        if self._calls > self._switch_after:
            return SpeakerRole.PATIENT
        return SpeakerRole.PRACTITIONER


@pytest.mark.asyncio
async def test_stt_worker_published_segment_preserves_speaker_role_from_buffer() -> None:
    """Drive partials (1st call: PRACTITIONER via mapper) and a final
    (4th call: mapper has switched to PATIENT). The buffer treats the
    final's role as authoritative; the published segment carries PATIENT.

    Note: the `RoleMapper` re-runs on every yielded segment in
    `SttWorker.run`, so the buffer never sees the STT-emitted
    `speaker_role`. The mapper's output is what propagates. We use
    a test-only mapper that flips from PRACTITIONER → PATIENT after
    3 calls (1 partial + 1 final + the WorkerManager or other overhead
    in practice is 2; we set 3 to be safe).
    """
    segments = [
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            speaker_role=SpeakerRole.OTHER,
            kind="partial",
            text="hello",
            start_ms=0,
            end_ms=100,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            speaker_role=SpeakerRole.OTHER,
            kind="final",
            text="hello",
            start_ms=0,
            end_ms=200,
        ),
    ]
    broker = MemoryBroker()
    await broker.start()
    role_mapper = _IdentityThenSwitchMapper()
    stt = _ScriptedSttService(segments)
    worker = SttWorker(broker, stt, role_mapper, "s1")
    try:
        worker.start()
        await worker.wait_ready()
        feed_task = asyncio.create_task(
            _publish_audio_chunks(broker, "s1", _audio_chunks(n=2))
        )

        out = await _drain_transcripts(broker, "s1", n=1)
        await feed_task

        assert len(out) == 1
        assert out[0].speaker_role == SpeakerRole.PATIENT
    finally:
        await worker.stop()
        await broker.stop()


@pytest.mark.asyncio
async def test_stt_worker_published_segment_start_end_ms_use_turn_bounds() -> None:
    """Drive partials with `(start_ms=100, end_ms=200)` then
    `(start_ms=200, end_ms=400)`, then a final with
    `(start_ms=400, end_ms=500)`. The published segment's
    `start_ms == 100` (earliest partial start) and `end_ms == 500`
    (final's end)."""
    segments = [
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            kind="partial",
            text="hello",
            start_ms=100,
            end_ms=200,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            kind="partial",
            text="hello there",
            start_ms=200,
            end_ms=400,
        ),
        TranscriptSegment(
            session_id="s1",
            speaker="agent",
            kind="final",
            text="hello there",
            start_ms=400,
            end_ms=500,
        ),
    ]
    broker, worker, _, _ = await _setup_worker(segments=segments)
    try:
        worker.start()
        await worker.wait_ready()
        feed_task = asyncio.create_task(
            _publish_audio_chunks(broker, "s1", _audio_chunks(n=3))
        )

        out = await _drain_transcripts(broker, "s1", n=1)
        await feed_task

        assert len(out) == 1
        assert out[0].start_ms == 100
        assert out[0].end_ms == 500
    finally:
        await worker.stop()
        await broker.stop()


@pytest.mark.asyncio
async def test_stt_worker_buffer_is_per_session_isolated() -> None:
    """Start two `SttWorker` instances on different sessions. The
    partials/finals on session A do NOT pollute session B's buffer
    (each worker owns its own buffer instance)."""
    broker = MemoryBroker()
    await broker.start()

    role_mapper = MockRoleMapper()

    async def _worker_for_session(session_id: str, text: str) -> SttWorker:
        stt = _ScriptedSttService(
            segments=[
                TranscriptSegment(
                    session_id=session_id,
                    speaker="agent",
                    kind="partial",
                    text=text,
                    start_ms=0,
                    end_ms=100,
                ),
                TranscriptSegment(
                    session_id=session_id,
                    speaker="agent",
                    kind="final",
                    text=text,
                    start_ms=0,
                    end_ms=200,
                ),
            ]
        )
        return SttWorker(broker, stt, role_mapper, session_id)

    worker_a = await _worker_for_session("sA", "alpha")
    worker_b = await _worker_for_session("sB", "beta")

    async def _audio_chunks_for(sid: str, n: int) -> AsyncIterator[AudioChunk]:
        for i in range(n):
            yield AudioChunk(
                session_id=sid,
                speaker="agent",
                seq=i,
                audio_b64=base64.b64encode(b"\x00" * 100).decode("ascii"),
                sample_rate=16_000,
                is_final=(i == n - 1),
            )

    try:
        worker_a.start()
        worker_b.start()
        await worker_a.wait_ready()
        await worker_b.wait_ready()

        async def feed(sid: str, n: int) -> None:
            await _publish_audio_chunks(broker, sid, _audio_chunks_for(sid, n))

        # Subscribe to BOTH topics FIRST so we don't miss any publishes.
        async with broker.subscribe(topic_transcript("sA")) as sub_a, \
                broker.subscribe(topic_transcript("sB")) as sub_b:
            feed_a = asyncio.create_task(feed("sA", 2))
            feed_b = asyncio.create_task(feed("sB", 2))

            msg_a = await asyncio.wait_for(sub_a.get(), timeout=5.0)
            seg_a = (
                TranscriptSegment.model_validate(msg_a)
                if isinstance(msg_a, dict)
                else msg_a
            )
            msg_b = await asyncio.wait_for(sub_b.get(), timeout=5.0)
            seg_b = (
                TranscriptSegment.model_validate(msg_b)
                if isinstance(msg_b, dict)
                else msg_b
            )

            await feed_a
            await feed_b

        assert seg_a.session_id == "sA"
        assert seg_a.text == "alpha"
        assert seg_a.kind is None
        assert seg_b.session_id == "sB"
        assert seg_b.text == "beta"
        assert seg_b.kind is None
    finally:
        await worker_a.stop()
        await worker_b.stop()
        await broker.stop()
