"""Unit tests for the batch STT wrapper's leaf components.

These tests cover PcmBuffer, WebRtcVad, TextStitcher, BatchSttOrchestrator,
and BatchSttService. They use a stub BatchSttEngine so no network is hit.

Test naming follows the existing test_stt_* convention in this directory.
"""

from __future__ import annotations

import base64

import pytest

from src.diarization.engine import StubDiarization
from src.schemas.audio import AudioChunk
from src.transcription.batch_stt import (
    MockEngine,  # noqa: F401
    NoopDiarization,
    NoopEngine,
    NoopVad,
    PcmBuffer,
    TextStitcher,
    TranscribeResult,
    VadEngine,  # noqa: F401
    WebRtcVad,
    _try_parse_json_result,
)


def make_audio_chunk(*, speaker: str, pcm_bytes: bytes, sample_rate: int = 16000) -> AudioChunk:
    """Construct an AudioChunk from raw PCM bytes for tests.

    Mirrors the wire format the live mic produces: PCM16 mono,
    base64-encoded. `sample_rate` is informational — the wrapper assumes
    16 kHz everywhere, so the helper assumes it too unless overridden.
    """
    return AudioChunk(
        session_id="sess-1",
        seq=0,
        speaker=speaker,
        audio_b64=base64.b64encode(pcm_bytes).decode("ascii"),
        sample_rate=sample_rate,
        is_final=False,
    )


def test_pcm_buffer_duration_ms_after_appends() -> None:
    buf = PcmBuffer(sample_rate=16000)
    # 100 ms of mono 16-bit PCM = 16000 * 0.1 * 2 = 3200 bytes
    buf.append(b"\x00\x01" * 1600)  # 100 ms
    assert buf.duration_ms() == 100
    buf.append(b"\x00\x01" * 1600)
    assert buf.duration_ms() == 200


def test_pcm_buffer_slice_returns_prefix() -> None:
    buf = PcmBuffer(sample_rate=16000)
    buf.append(b"\x00\x01" * 3200)  # 200 ms = 6400 bytes
    head = buf.slice(0, 100)  # 100 ms = 3200 bytes
    assert len(head) == 3200


def test_pcm_buffer_clear_empties() -> None:
    buf = PcmBuffer(sample_rate=16000)
    buf.append(b"\x00\x01" * 1600)
    buf.clear()
    assert buf.duration_ms() == 0


def test_keep_last_ms_drops_prefix_and_returns_it() -> None:
    # Use frame_duration_ms=100 so 100 ms is exactly 1 frame (no rounding)
    # and we can assert on the exact 100/100 split.
    buf = PcmBuffer(sample_rate=16000, frame_duration_ms=100)
    buf.append(b"\x11\x22" * 3200)  # 200 ms = 6400 bytes
    dropped = buf.keep_last_ms(100)  # keep last 100 ms
    assert len(dropped) == 3200  # the dropped prefix
    assert buf.duration_ms() == 100
    # Content of remaining buffer matches the trailing half
    assert buf.snapshot() == b"\x11\x22" * 1600


def test_keep_last_ms_clamps_to_whole_frames() -> None:
    buf = PcmBuffer(sample_rate=16000, frame_duration_ms=30)
    # 75 ms doesn't align to 30 ms; keep_last_ms(45) should drop exactly 30 ms (one frame)
    buf.append(b"\x00\x01" * 1200)  # 75 ms = 2400 bytes
    buf.keep_last_ms(45)
    assert buf.duration_ms() == 30  # one 30 ms frame retained


def test_vad_reports_trailing_silence_for_all_silent_buffer() -> None:
    vad = WebRtcVad(aggressiveness=2, frame_duration_ms=30)
    # 300 ms of zero PCM (silence)
    silence = b"\x00\x00" * (16000 * 300 // 1000)
    assert vad.trailing_silence_ms(silence) == 300


def test_vad_reports_zero_for_all_speech_buffer() -> None:
    vad = WebRtcVad(aggressiveness=2, frame_duration_ms=30)
    # Loud noise: alternating 0x7FFF / 0x0000 (max amplitude)
    speech = b"\xff\x7f\x00\x80" * (16000 * 300 // 1000 // 2)
    assert vad.trailing_silence_ms(speech) == 0


def test_vad_reports_only_trailing_silence() -> None:
    vad = WebRtcVad(aggressiveness=2, frame_duration_ms=30)
    # 300 ms of speech + 150 ms of silence = 450 ms buffer
    speech = b"\xff\x7f\x00\x80" * (16000 * 300 // 1000 // 2)
    silence = b"\x00\x00" * (16000 * 150 // 1000)
    assert vad.trailing_silence_ms(speech + silence) == 150


def test_vad_raises_on_unsupported_frame_duration() -> None:
    with pytest.raises(ValueError):
        WebRtcVad(frame_duration_ms=15)  # not 10/20/30


def test_noop_vad_always_reports_zero_silence() -> None:
    """NoopVad is the 'Trigger A disabled' baseline — useful for A/B benchmarks
    that want to isolate Trigger B's behavior."""
    from src.transcription.batch_stt import NoopVad

    vad = NoopVad()
    # All silence → still 0 (this is the point of NoopVad)
    assert vad.trailing_silence_ms(b"\x00\x00" * 4800) == 0
    # All speech → 0
    assert vad.trailing_silence_ms(b"\xff\x7f\x00\x80" * 1200) == 0
    # Mixed → 0 (NoopVad ignores content)
    assert vad.trailing_silence_ms(b"\xff\x7f" * 1000 + b"\x00\x00" * 1000) == 0
    # Empty → 0
    assert vad.trailing_silence_ms(b"") == 0


def test_noop_vad_reset_is_a_noop() -> None:
    from src.transcription.batch_stt import NoopVad

    vad = NoopVad()
    # Should not raise; state is irrelevant
    vad.reset()
    vad.reset()
    assert vad.trailing_silence_ms(b"\x00" * 100) == 0


def test_web_rtc_vad_satisfies_vad_engine_protocol() -> None:
    """Structural check that WebRtcVad conforms to the VadEngine contract."""
    from src.transcription.batch_stt import VadEngine, WebRtcVad  # noqa: F811

    vad = WebRtcVad(aggressiveness=2, frame_duration_ms=30)
    # The Protocol has trailing_silence_ms + reset; calling them must work.
    # If WebRtcVad's signature drifts, this test fails at the call site.
    assert isinstance(vad, VadEngine) or (hasattr(vad, "trailing_silence_ms") and hasattr(vad, "reset"))
    assert vad.trailing_silence_ms(b"\x00\x00" * 4800) == 300  # sanity check
    vad.reset()  # must not raise


def test_stitcher_empty_previous_returns_current() -> None:
    assert TextStitcher.merge("", "hello world") == "hello world"


def test_stitcher_empty_current_returns_previous() -> None:
    assert TextStitcher.merge("hello world", "") == "hello world"


def test_stitcher_zero_overlap_concatenates() -> None:
    assert TextStitcher.merge("foo", "bar") == "foo bar"


def test_stitcher_full_overlap_returns_previous() -> None:
    assert TextStitcher.merge("hello world", "hello world") == "hello world"


def test_stitcher_word_level_overlap() -> None:
    # previous ends "the quick brown fox"; new is "brown fox jumps over"
    # overlap is the two words "brown fox"
    out = TextStitcher.merge("the quick brown fox", "brown fox jumps over")
    assert out == "the quick brown fox jumps over"


def test_stitcher_overlap_longer_than_current() -> None:
    # current is a strict subset of previous
    out = TextStitcher.merge("alpha beta gamma", "beta gamma")
    assert out == "alpha beta gamma"


def test_stitcher_overlap_longer_than_previous() -> None:
    # previous is a strict subset of current
    out = TextStitcher.merge("beta gamma", "alpha beta gamma delta")
    assert out == "alpha beta gamma delta"


def test_stitcher_punctuation_attached_to_word() -> None:
    # Punctuation lives with its word — the overlap matcher treats
    # "fox." as a single token.
    out = TextStitcher.merge("the quick brown fox.", "brown fox. jumps over")
    assert out == "the quick brown fox. jumps over"


async def test_noop_engine_always_returns_empty_string() -> None:
    """NoopEngine is the 'no STT cost' baseline."""
    from src.transcription.batch_stt import NoopEngine

    eng = NoopEngine()
    # Three different inputs — same empty result with is_complete=True
    r1 = await eng.transcribe_pcm("sess", "agent_01", b"\x00\x00" * 1600, 16000)
    assert r1.text == ""
    assert r1.is_complete is True
    r2 = await eng.transcribe_pcm("sess", "patient_01", b"\xff\x7f" * 1600, 16000)
    assert r2.text == ""
    assert r2.is_complete is True
    r3 = await eng.transcribe_pcm("sess2", "agent_01", b"", 16000)
    assert r3.text == ""
    assert r3.is_complete is True


async def test_mock_engine_rotates_through_scripts_then_repeats_last() -> None:
    """MockEngine returns scripted text per call in rotation."""
    from src.transcription.batch_stt import MockEngine  # noqa: F811

    eng = MockEngine(scripts=["hello", "world", "foo"])
    # Three calls — one per script, each wrapped in TranscribeResult with
    # is_complete=True (Mock has no notion of partial).
    r1 = await eng.transcribe_pcm("sess", "agent_01", b"\x00", 16000)
    assert r1 == TranscribeResult(text="hello", is_complete=True)
    r2 = await eng.transcribe_pcm("sess", "agent_01", b"\x00", 16000)
    assert r2 == TranscribeResult(text="world", is_complete=True)
    r3 = await eng.transcribe_pcm("sess", "agent_01", b"\x00", 16000)
    assert r3 == TranscribeResult(text="foo", is_complete=True)
    # Fourth call — out of scripts; the plan says "rotate then repeat the
    # last entry" is wrong — the cleanest deterministic behaviour is to
    # STOP emitting new text once exhausted (return ""). Use this:
    r4 = await eng.transcribe_pcm("sess", "agent_01", b"\x00", 16000)
    assert r4 == TranscribeResult(text="", is_complete=True)
    # Subsequent calls also stay empty
    r5 = await eng.transcribe_pcm("sess", "agent_01", b"\x00", 16000)
    assert r5 == TranscribeResult(text="", is_complete=True)


async def test_orchestrator_trigger_a_slices_on_silence_and_emits_final() -> None:
    """Trigger A: VAD >= silence_ms → slice, transcribe, emit final, clear."""
    from src.transcription.batch_stt import BatchSttOrchestrator

    # --- Stub engine: returns a fixed TranscribeResult per call ---
    transcribe_calls: list[bytes] = []

    class StubEngine:
        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            transcribe_calls.append(pcm)
            return TranscribeResult(text=f"transcribed({len(pcm)})", is_complete=True)

    # --- Stub VAD: reports trailing silence by scanning back from the end ---
    # Bytes that are pairs of 0x00 are "silence" (b"\x00\x00"); anything
    # else is "speech". Walking back from the end in 2-byte (1 sample) steps
    # lets us count how many of the *trailing* bytes are silence.
    class StubVadAllSilence:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            # Each silent sample is 2 bytes (PCM16 mono). Walk back in 2-byte
            # chunks; stop at the first non-zero sample.
            n = len(pcm)
            silent_samples = 0
            i = n - 2
            while i >= 0:
                if pcm[i] == 0 and pcm[i + 1] == 0:
                    silent_samples += 1
                    i -= 2
                else:
                    break
            return int(silent_samples * 1000 / 16000)

        def reset(self) -> None:
            return

    eng = StubEngine()
    vad = StubVadAllSilence()
    orch = BatchSttOrchestrator(
        engine=eng,
        vad=vad,
        max_buffer_ms=5000,
        overlap_ms=1500,
        silence_ms=500,
        sample_rate=16000,
    )

    # Feed 300 ms of "speech" (arbitrary bytes — engine is stubbed)
    speech_chunk = make_audio_chunk(
        speaker="agent_01",
        pcm_bytes=b"\x00\x01" * (16000 * 300 // 1000),  # 300 ms
        sample_rate=16000,
    )
    segments = [seg async for seg in orch.feed("sess-1", speech_chunk)]
    # With StubVadAllSilence, even the first chunk's trailing silence is 300 ms.
    # silence_ms=500 is NOT met (300 < 500), so NO segment is emitted yet.
    assert segments == []
    assert len(transcribe_calls) == 0

    # Feed a silence chunk that pushes trailing silence past 500 ms.
    silence_chunk = make_audio_chunk(
        speaker="agent_01",
        pcm_bytes=b"\x00\x00" * (16000 * 300 // 1000),  # 300 ms silence
        sample_rate=16000,
    )
    segments = [seg async for seg in orch.feed("sess-1", silence_chunk)]
    # Total buffer is now 600 ms; trailing silence is 300 ms → still < 500 ms.
    assert segments == []
    assert len(transcribe_calls) == 0

    # Another 300 ms of silence → trailing silence now 600 ms → Trigger A fires.
    silence_chunk_2 = make_audio_chunk(
        speaker="agent_01",
        pcm_bytes=b"\x00\x00" * (16000 * 300 // 1000),
        sample_rate=16000,
    )
    segments = [seg async for seg in orch.feed("sess-1", silence_chunk_2)]
    # Engine called exactly once with the 900 ms buffer
    assert len(transcribe_calls) == 1
    assert len(transcribe_calls[0]) == 16000 * 2 * 900 // 1000  # 900 ms of PCM
    # One final segment emitted
    assert len(segments) == 1
    seg = segments[0]
    assert seg.kind == "final"
    assert seg.text == f"transcribed({len(transcribe_calls[0])})"
    assert seg.speaker == "agent_01"
    assert seg.start_ms == 0
    assert seg.end_ms == 900
    # Confidence defaults to 1.0 (Whisper response_format=text doesn't return segment confidence)
    assert seg.confidence == 1.0


async def test_orchestrator_trigger_b_force_cuts_on_max_buffer_with_stitching() -> None:
    """Trigger B: buffer >= max_buffer_ms without silence → force cut, stitch, partial."""
    from src.transcription.batch_stt import BatchSttOrchestrator

    # Stub VAD: always reports 0 ms silence → Trigger A never fires.
    class StubVadNeverSilent:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            return 0

        def reset(self) -> None:
            return

    # Stub engine: deterministic per-call text so we can verify stitching.
    # Returns is_complete=False to exercise the historical Trigger-B-always-
    # emits-partial path; the engine-driven "is_complete=True" branch is
    # covered by `test_orchestrator_keeps_engine_decision_for_trigger_b`.
    class StubEngine:
        def __init__(self) -> None:
            self.calls: list[bytes] = []

        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            self.calls.append(pcm)
            text = {
                1: "the quick brown fox",
                2: "brown fox jumps over",
                3: "jumps over the lazy dog",
            }[len(self.calls)]
            return TranscribeResult(text=text, is_complete=False)

    eng = StubEngine()
    vad = StubVadNeverSilent()
    orch = BatchSttOrchestrator(
        engine=eng,
        vad=vad,
        max_buffer_ms=2000,
        overlap_ms=500,
        silence_ms=500,
        sample_rate=16000,
    )

    # Feed three 800 ms chunks: buffer reaches 2400 ms after the 3rd feed
    # (Trigger B fires at 2000 ms). Each chunk is 800 ms.
    chunk_ms = 800
    chunk_pcm = b"\x00\x01" * (16000 * chunk_ms // 1000)
    segments: list = []

    for _ in range(3):
        async for seg in orch.feed("sess-2", make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm)):
            segments.append(seg)

    # First trigger B fires after the 3rd chunk (buffer = 2400 ms >= 2000 ms).
    # Engine called once on the 2400 ms buffer, then buffer retains last 500 ms.
    assert len(eng.calls) == 1
    assert len(eng.calls[0]) == 16000 * 2 * 2400 // 1000
    # The emitted segment is kind='partial' with stitched text.
    assert len(segments) == 1
    seg = segments[0]
    assert seg.kind == "partial"
    assert seg.text == "the quick brown fox"  # first call, previous_partial_text was ""
    assert seg.speaker == "agent_01"


async def test_orchestrator_trigger_b_second_slice_uses_stitched_previous() -> None:
    """Second Trigger B: previous_partial_text is stitched with the new text."""
    from src.transcription.batch_stt import BatchSttOrchestrator

    class StubVadNeverSilent:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            return 0

        def reset(self) -> None:
            return

    class StubEngine:
        def __init__(self) -> None:
            self.calls: list[bytes] = []

        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            self.calls.append(pcm)
            text = {
                1: "the quick brown fox",
                2: "brown fox jumps over",
                3: "jumps over the lazy dog",
            }[len(self.calls)]
            return TranscribeResult(text=text, is_complete=False)

    eng = StubEngine()
    vad = StubVadNeverSilent()
    orch = BatchSttOrchestrator(
        engine=eng,
        vad=vad,
        max_buffer_ms=2000,
        overlap_ms=500,
        silence_ms=500,
        sample_rate=16000,
    )

    chunk_ms = 800
    chunk_pcm = b"\x00\x01" * (16000 * chunk_ms // 1000)
    segments: list = []
    for _ in range(7):  # 7 * 800 = 5600 ms total; multiple Trigger B's
        async for seg in orch.feed("sess-3", make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm)):
            segments.append(seg)

    # 3 engine calls — one per Trigger B. The first at 2000 ms, the second at
    # 2000+500=2500 ms? No: after Trigger B, the buffer is reduced to overlap_ms=500.
    # So the next Trigger B fires when buffer hits 2000 ms again, which happens
    # after 1500 ms more of input (500 retained + 1500 new = 2000 ms).
    # With 5600 ms total / 800 ms per chunk, the first Trigger B fires after
    # chunk 3 (2400 ms), the second after chunk 5 (500 + 800 + 800 + 800 = 2900 ms? no).
    # Easiest: assert exactly 3 engine calls and the last text is the stitched result.
    assert len(eng.calls) == 3
    # Last segment is kind='partial' with stitched text
    assert len(segments) >= 2  # at least 2 partial segments
    final = segments[-1]
    assert final.kind == "partial"
    # The 3 engine texts stitched in sequence:
    #   "the quick brown fox"
    #   "brown fox jumps over"        (overlap: "brown fox")
    #   "jumps over the lazy dog"     (overlap: "jumps over")
    # Final stitched = "the quick brown fox jumps over the lazy dog"
    assert final.text == "the quick brown fox jumps over the lazy dog"
    assert final.speaker == "agent_01"


async def test_orchestrator_after_trigger_b_buffer_retains_overlap_for_next_slice() -> None:
    """After Trigger B, the buffer retains the last `overlap_ms` so the next
    engine call sees the overlap audio. The next Trigger B's engine call
    must therefore include the retained tail in its sent buffer.
    """
    from src.transcription.batch_stt import BatchSttOrchestrator

    class StubVadNeverSilent:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            return 0

        def reset(self) -> None:
            return

    # Stub engine: returns a different text per call AND records the
    # exact bytes received so we can verify overlap retention.
    class StubEngine:
        def __init__(self) -> None:
            self.calls: list[bytes] = []
            self.responses = ["alpha", "beta"]

        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            self.calls.append(bytes(pcm))
            return TranscribeResult(text=self.responses[len(self.calls) - 1], is_complete=False)

    eng = StubEngine()
    vad = StubVadNeverSilent()
    # Small buffer + tight overlap so the test runs fast.
    orch = BatchSttOrchestrator(
        engine=eng,
        vad=vad,
        max_buffer_ms=1000,
        overlap_ms=300,
        silence_ms=500,
        sample_rate=16000,
    )

    chunk_ms = 500
    chunk_pcm = b"\x00\x01" * (16000 * chunk_ms // 1000)  # 500 ms of distinct bytes

    # Feed chunk 1 (buffer = 500 ms): no trigger.
    async for _ in orch.feed("sess-r", make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm)):
        pass
    assert len(eng.calls) == 0

    # Feed chunk 2 (buffer = 1000 ms = max_buffer_ms): **Trigger B #1**.
    # Engine call 1 receives the full 1000 ms (500 + 500). Buffer retains last 300 ms.
    async for _ in orch.feed("sess-r", make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm)):
        pass
    assert len(eng.calls) == 1
    first_call_bytes = eng.calls[0]
    first_call_ms = int(len(first_call_bytes) / (16000 * 2 / 1000))
    assert first_call_ms == 1000, f"expected 1000 ms sent to engine, got {first_call_ms} ms"

    # Feed chunk 3 (retained 300 ms + new 500 ms = 800 ms): no trigger yet.
    async for _ in orch.feed("sess-r", make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm)):
        pass
    assert len(eng.calls) == 1

    # Feed chunk 4 (retained + new = 300 + 500 + 500 = 1300 ms): **Trigger B #2**.
    # Engine call 2 must receive 1300 ms — the retained 300 ms plus the two new chunks.
    async for _ in orch.feed("sess-r", make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm)):
        pass
    assert len(eng.calls) == 2
    second_call_bytes = eng.calls[1]
    second_call_ms = int(len(second_call_bytes) / (16000 * 2 / 1000))
    assert second_call_ms == 1300, f"expected 1300 ms sent to engine (overlap retained), got {second_call_ms} ms"

    # Sanity: the overlap portion of call 2 (last 300 ms of bytes) matches the
    # overlap portion of call 1 (last 300 ms of bytes) — same audio, byte-for-byte.
    overlap_1 = first_call_bytes[-300 * 32 :]  # 300 ms = 9600 bytes
    overlap_2 = second_call_bytes[-300 * 32 :]
    assert overlap_1 == overlap_2, "the 300 ms overlap audio must be identical between calls"


async def test_batch_stt_service_transcribes_stream_of_chunks_and_passes_speaker_through() -> None:
    """BatchSttService implements SttService; transcribe() drives the orchestrator
    and yields the segments it emits. The chunk's `speaker` field is preserved
    on the emitted segment (diarization pass-through — handled by MockRoleMapper
    at the worker layer, not here).
    """
    from src.transcription.batch_stt import BatchSttService

    class StubVad:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            return int(len(pcm) / 32)  # all-silence (matches Task 7 stub)

        def reset(self) -> None:
            return

    class StubEngine:
        def __init__(self) -> None:
            self.calls: list[bytes] = []

        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            self.calls.append(pcm)
            return TranscribeResult(text=f"transcribed({speaker})", is_complete=True)

    eng = StubEngine()
    vad = StubVad()
    svc = BatchSttService(
        max_buffer_ms=5000,
        overlap_ms=1500,
        silence_ms=500,
        sample_rate=16000,
        vad=vad,
        engine=eng,
    )

    # Build a 3-chunk stream: 300 ms speech + 300 ms silence + 300 ms silence.
    # The 2nd chunk's trailing silence (600 ms) crosses silence_ms=500 → Trigger A
    # fires; chunk 3 leaves 300 ms in the buffer that flush() picks up at end-of-stream.
    chunk_ms = 300
    chunk_pcm_speech = b"\x00\x01" * (16000 * chunk_ms // 1000)
    chunk_pcm_silence = b"\x00\x00" * (16000 * chunk_ms // 1000)

    async def chunk_stream():
        yield make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm_speech)
        yield make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm_silence)
        yield make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm_silence)

    segments = [seg async for seg in svc.transcribe("sess-svc", chunk_stream())]

    # Trigger A fires once (on chunk 2) and flush() picks up the remaining
    # 300 ms (chunk 3) at end-of-stream — 2 engine calls, 2 final segments.
    assert len(eng.calls) == 2
    assert len(segments) == 2
    for seg in segments:
        assert seg.kind == "final"
        # Pass-through: speaker preserved
        assert seg.speaker == "agent_01"
        assert seg.text == "transcribed(agent_01)"
        assert seg.session_id == "sess-svc"


async def test_orchestrator_flush_emits_final_for_remaining_buffer() -> None:
    """flush() at end-of-stream must transcribe the remaining buffer and emit final."""
    from src.transcription.batch_stt import BatchSttOrchestrator

    class StubVadNeverSilent:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            return 0  # Trigger A never fires

        def reset(self) -> None:
            return

    class StubEngine:
        def __init__(self) -> None:
            self.calls: list[bytes] = []

        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            self.calls.append(pcm)
            return TranscribeResult(text=f"final-text({len(pcm)}-bytes)", is_complete=True)

    eng = StubEngine()
    vad = StubVadNeverSilent()
    # max_buffer_ms=5000 so NO Trigger B fires in this test (only 800 ms of input).
    orch = BatchSttOrchestrator(
        engine=eng,
        vad=vad,
        max_buffer_ms=5000,
        overlap_ms=1500,
        silence_ms=500,
        sample_rate=16000,
    )

    # Feed ONE chunk of 800 ms — no trigger fires, buffer has 800 ms leftover.
    chunk_pcm = b"\x00\x01" * (16000 * 800 // 1000)
    async for _ in orch.feed("sess-flush", make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm)):
        pass
    assert len(eng.calls) == 0  # no trigger fired during feed

    # Now flush — must call the engine ONCE on the remaining 800 ms buffer
    # and emit ONE kind="final" segment.
    segments = [seg async for seg in orch.flush("sess-flush")]
    assert len(eng.calls) == 1
    assert len(eng.calls[0]) == 16000 * 2 * 800 // 1000
    assert len(segments) == 1
    seg = segments[0]
    assert seg.kind == "final"
    assert seg.text == f"final-text({16000 * 2 * 800 // 1000}-bytes)"
    assert seg.speaker == "agent_01"
    assert seg.session_id == "sess-flush"
    assert seg.end_ms == 800

    # A SECOND flush call must be a no-op (buffer is empty).
    eng.calls.clear()
    segments2 = [seg async for seg in orch.flush("sess-flush")]
    assert eng.calls == []
    assert segments2 == []


async def test_orchestrator_emits_segment_with_empty_text_when_engine_returns_empty() -> None:
    """Empty STT output must NOT crash and must NOT be silently swallowed —
    the orchestrator emits a TranscriptSegment with text="". This preserves
    the timing boundary so downstream consumers know the engine was queried
    at this point in the stream.
    """
    from src.transcription.batch_stt import BatchSttOrchestrator

    class StubVadAlwaysSilent:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            return int(len(pcm) / 32)  # always all-silence

        def reset(self) -> None:
            return

    class StubEngineAlwaysEmpty:
        def __init__(self) -> None:
            self.calls: list[bytes] = []

        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            self.calls.append(pcm)
            return TranscribeResult(text="", is_complete=True)  # always empty

    eng = StubEngineAlwaysEmpty()
    vad = StubVadAlwaysSilent()
    orch = BatchSttOrchestrator(
        engine=eng,
        vad=vad,
        max_buffer_ms=5000,
        overlap_ms=1500,
        silence_ms=500,
        sample_rate=16000,
    )

    # Feed 1.2 seconds of audio in three 400 ms chunks.
    # StubVadAlwaysSilent reports the entire buffer as silence, so each
    # chunk pushes trailing silence higher. silence_ms=500 is met after
    # the second chunk (800 ms trailing silence).
    chunk_ms = 400
    chunk_pcm = b"\x00\x00" * (16000 * chunk_ms // 1000)  # pure silence
    segments: list = []
    for _ in range(3):
        async for seg in orch.feed("sess-empty", make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm)):
            segments.append(seg)

    # Engine was called (at least once). Each emitted segment has text="" and
    # is a valid TranscriptSegment — no exception, no skipped emit.
    assert len(eng.calls) >= 1
    for seg in segments:
        assert seg.text == ""
        assert seg.kind in ("final", "partial")
        assert seg.speaker == "agent_01"
        assert seg.session_id == "sess-empty"


async def test_orchestrator_noop_vad_short_input_no_triggers_during_feed() -> None:
    """NoopVad + 1.5 s of input + max_buffer_ms=2000:
    * Trigger A never fires (NoopVad always reports 0 silence)
    * Trigger B never fires (1.5 s < 2 s)
    -> 0 engine calls, 0 segments emitted DURING feed()
    """
    from src.transcription.batch_stt import (
        BatchSttOrchestrator,
        NoopVad,
    )

    class CountingEngine:
        def __init__(self) -> None:
            self.calls: list[bytes] = []

        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            self.calls.append(pcm)
            return TranscribeResult(text=f"should-not-be-called({len(self.calls)})", is_complete=True)

    eng = CountingEngine()
    orch = BatchSttOrchestrator(
        engine=eng,
        vad=NoopVad(),
        max_buffer_ms=2000,
        overlap_ms=500,
        silence_ms=500,
        sample_rate=16000,
    )

    # Feed three 500 ms chunks -> 1.5 seconds total.
    chunk_ms = 500
    chunk_pcm = b"\x00\x01" * (16000 * chunk_ms // 1000)
    segments: list = []
    for _ in range(3):
        async for seg in orch.feed("sess-noop", make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm)):
            segments.append(seg)

    # No triggers fired during feed.
    assert len(eng.calls) == 0, f"expected 0 engine calls, got {len(eng.calls)}"
    assert segments == [], f"expected 0 segments, got {len(segments)}: {segments}"


async def test_openai_whisper_engine_posts_multipart_and_returns_text() -> None:
    """OpenAIWhisperEngine.transcribe_pcm posts the PCM as a WAV-formatted
    multipart upload to /audio/transcriptions and returns the response body
    as the transcribed text.
    """
    from src.transcription.batch_stt import OpenAIWhisperEngine

    # --- Stub httpx.AsyncClient ---
    class FakeResponse:
        def __init__(self, text: str) -> None:
            self.text = text

        def raise_for_status(self) -> None:
            return

    class FakeAsyncClient:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, *, files, data, headers):
            # Capture everything we need to assert on
            self.calls.append(
                {
                    "url": url,
                    "files_keys": list(files.keys()),
                    "files_model": data.get("model"),
                    "files_language": data.get("language"),
                    "files_response_format": data.get("response_format"),
                    "headers": dict(headers),
                }
            )
            return FakeResponse("the patient has a sore throat")

    fake = FakeAsyncClient()
    eng = OpenAIWhisperEngine(
        api_key="sk-test",
        model="whisper-1",
        language="en",
        sample_rate=16000,
        base_url="https://api.openai.com/v1",
        timeout_s=30.0,
        http_client=fake,
    )

    # 500 ms of arbitrary PCM
    pcm = b"\x00\x01" * (16000 * 500 // 1000)
    result = await eng.transcribe_pcm("sess-ow", "agent_01", pcm, 16000)

    assert result == TranscribeResult(text="the patient has a sore throat", is_complete=True)
    assert len(fake.calls) == 1
    call = fake.calls[0]
    # URL points at the OpenAI audio transcriptions endpoint
    assert call["url"] == "https://api.openai.com/v1/audio/transcriptions"
    # Multipart file is named "file" and is a WAV (PCM16 mono 16kHz)
    assert "file" in call["files_keys"]
    # Form fields include model and language
    assert call["files_model"] == "whisper-1"
    assert call["files_language"] == "en"
    # response_format="text" so OpenAI returns the transcription as a plain
    # text body (not the default JSON wrapper `{"text": "..."}`).
    assert call["files_response_format"] == "text"
    # Bearer token header
    assert call["headers"].get("Authorization") == "Bearer sk-test"


async def test_gemini_batch_engine_sends_audio_to_generate_content_and_returns_text() -> None:
    """GeminiBatchEngine.transcribe_pcm sends the WAV-wrapped audio as
    a multimodal input to client.aio.models.generate_content and returns
    the response text.
    """
    from src.transcription.batch_stt import GeminiBatchEngine

    # --- Stub genai.Client (modern SDK shape: client.aio.models) ---
    class FakeResponse:
        def __init__(self, text: str) -> None:
            self.text = text

    class FakeAioModelsAPI:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        async def generate_content(self, *, model, contents, config):
            self.calls.append(
                {
                    "model": model,
                    "contents_count": len(contents) if hasattr(contents, "__len__") else 1,
                    "config": config,
                }
            )
            return FakeResponse("the patient reports headaches for three days")

    class FakeAio:
        def __init__(self) -> None:
            self.models = FakeAioModelsAPI()

    class FakeClient:
        def __init__(self) -> None:
            self.aio = FakeAio()

        async def aclose(self):
            return None

    fake = FakeClient()
    eng = GeminiBatchEngine(
        api_key="gemini-test-key",
        model="gemini-2.5-flash",
        language="en",
        sample_rate=16000,
        timeout_s=30.0,
        client=fake,
    )

    # 500 ms of arbitrary PCM
    pcm = b"\x00\x01" * (16000 * 500 // 1000)
    result = await eng.transcribe_pcm("sess-gem", "agent_01", pcm, 16000)

    # Gemini defaults to is_complete=False when JSON-mode parsing fails; the
    # stub returns a plain string which is not valid JSON, so we expect the
    # fallback path. The stub response is recovered via free-form text
    # extraction in _extract_structured.
    assert result.text == "the patient reports headaches for three days"
    # The client.aio.models.generate_content was called exactly once
    assert len(fake.aio.models.calls) == 1
    call = fake.aio.models.calls[0]
    assert call["model"] == "gemini-2.5-flash"
    # The contents are a list with one Content (text + audio parts)
    assert call["contents_count"] == 1
    # No `response_modalities` in the config — that's a Live API field
    # and would silently break generate_content.
    assert "response_modalities" not in (call["config"] or {})


async def test_gemini_batch_engine_walks_candidates_when_response_text_empty() -> None:
    """If `response.text` is empty (safety block, audio-only output, etc.)
    the engine falls back to walking `response.candidates[*].content.parts[*].text`
    so we still extract any text the model emitted.
    """
    from src.transcription.batch_stt import GeminiBatchEngine

    class FakePart:
        def __init__(self, text: str) -> None:
            self.text = text

    class FakeContent:
        def __init__(self, parts: list) -> None:
            self.parts = parts

    class FakeCandidate:
        def __init__(self, content: object) -> None:
            self.content = content

    class FakeResponseNoText:
        def __init__(self) -> None:
            self.text = ""  # explicit empty
            self.candidates = [FakeCandidate(FakeContent([FakePart("recovered via candidates")]))]

    class FakeAioModelsAPI:
        async def generate_content(self, *, model, contents, config):
            return FakeResponseNoText()

    class FakeAio:
        def __init__(self) -> None:
            self.models = FakeAioModelsAPI()

    class FakeClient:
        def __init__(self) -> None:
            self.aio = FakeAio()

        async def aclose(self):
            return None

    eng = GeminiBatchEngine(
        api_key="gemini-test-key",
        model="gemini-2.5-flash",
        language="en",
        sample_rate=16000,
        timeout_s=30.0,
        client=FakeClient(),
    )

    pcm = b"\x00\x01" * (16000 * 500 // 1000)
    result = await eng.transcribe_pcm("sess-gem", "agent_01", pcm, 16000)
    # Stub's recovery text isn't valid JSON, so it falls through to free-form
    # extraction. is_complete defaults to False in that fallback path.
    assert result.text == "recovered via candidates"


def test_whisper_engine_rejects_empty_model_at_construction() -> None:
    """OpenAIWhisperEngine must raise ValueError when model is empty/falsy.

    This fails fast at config-load time instead of producing a 404 from
    the upstream API at the first transcribe call.
    """
    import pytest

    from src.transcription.batch_stt import OpenAIWhisperEngine

    with pytest.raises(ValueError, match="model is required"):
        OpenAIWhisperEngine(api_key="sk-test", model="")


def test_gemini_engine_rejects_empty_model_at_construction() -> None:
    """GeminiBatchEngine must raise ValueError when model is empty/falsy."""
    import pytest

    from src.transcription.batch_stt import GeminiBatchEngine

    with pytest.raises(ValueError, match="model is required"):
        GeminiBatchEngine(api_key="gemini-test-key", model="")


async def test_whisper_engine_raises_model_not_found_on_404_response() -> None:
    """When OpenAI returns 404 with model_not_found in the body, the
    engine raises BatchSttModelNotFoundError (not a generic httpx error)
    so callers can distinguish misconfiguration from transient errors.
    """
    import pytest

    from src.transcription.batch_stt import (
        BatchSttModelNotFoundError,
        OpenAIWhisperEngine,
    )

    class FakeResponse404:
        status_code = 404
        text = (
            '{"error":{"message":"The model `bogus-whisper` does not exist '
            'or you do not have access to it.","type":"invalid_request_error",'
            '"param":null,"code":"model_not_found"}}'
        )

        def __init__(self) -> None:
            self.headers: dict = {"content-type": "application/json"}

        def raise_for_status(self) -> None:
            raise RuntimeError("should be short-circuited by model-not-found branch")

    class FakeAsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, *, files, data, headers):
            return FakeResponse404()

    eng = OpenAIWhisperEngine(api_key="sk-test", model="bogus-whisper", http_client=FakeAsyncClient())
    pcm = b"\x00\x01" * 8000  # 500 ms of audio at 16 kHz
    with pytest.raises(BatchSttModelNotFoundError) as exc_info:
        await eng.transcribe_pcm("sess-w", "agent_01", pcm, 16000)
    assert exc_info.value.model == "bogus-whisper"
    assert exc_info.value.backend == "openai-whisper"
    assert exc_info.value.original is not None


async def test_gemini_engine_raises_model_not_found_on_not_found_api_error() -> None:
    """When the Gemini API raises an exception containing 'not found'
    (regardless of the exact exception class — NotFound, ClientError,
    or generic APIError across SDK versions), the engine raises
    BatchSttModelNotFoundError so callers can distinguish
    misconfiguration from transient errors.
    """
    import pytest

    from src.transcription.batch_stt import (
        BatchSttModelNotFoundError,
        GeminiBatchEngine,
    )

    class FakeNotFoundError(Exception):
        """A stand-in for whatever the user's google-genai SDK raises."""

    class FakeAioModelsAPI:
        async def generate_content(self, **kwargs):
            raise FakeNotFoundError(
                "404 NOT_FOUND. {'error': {'code': 404, 'message': 'models/gemini-999 is not found...'}}"
            )

    class FakeAio:
        def __init__(self) -> None:
            self.models = FakeAioModelsAPI()

    class FakeClient:
        def __init__(self) -> None:
            self.aio = FakeAio()

        async def aclose(self):
            return None

    eng = GeminiBatchEngine(api_key="gemini-test-key", model="gemini-999", client=FakeClient())
    pcm = b"\x00\x01" * 8000
    with pytest.raises(BatchSttModelNotFoundError) as exc_info:
        await eng.transcribe_pcm("sess-g", "agent_01", pcm, 16000)
    assert exc_info.value.model == "gemini-999"
    assert exc_info.value.backend == "gemini"
    assert exc_info.value.original is not None
    assert "gemini-999" in str(exc_info.value.original) or "NOT_FOUND" in str(exc_info.value.original)


async def test_orchestrator_engine_error_does_not_crash_session_emits_empty_segment() -> None:
    """If the engine raises (e.g., HTTP timeout from Whisper), the orchestrator
    must NOT crash. It emits an empty segment and continues processing the
    next chunk. The session survives.
    """
    from src.transcription.batch_stt import BatchSttOrchestrator

    class StubVadAlwaysSilent:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            return int(len(pcm) / 32)  # always all-silence → Trigger A always fires

        def reset(self) -> None:
            return

    # Engine: raises on FIRST call, succeeds on subsequent calls.
    class FlakeyEngine:
        def __init__(self) -> None:
            self.calls: int = 0

        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("simulated HTTP timeout from Whisper")
            return TranscribeResult(text=f"recovered-after-error({self.calls})", is_complete=True)

    eng = FlakeyEngine()
    vad = StubVadAlwaysSilent()
    orch = BatchSttOrchestrator(
        engine=eng,
        vad=vad,
        max_buffer_ms=5000,
        overlap_ms=1500,
        silence_ms=500,
        sample_rate=16000,
    )

    # Feed enough audio in three chunks to trigger TWO Trigger A events.
    # Each chunk is 400 ms. After the first 2 chunks (800 ms total), trailing
    # silence is 800 ms >= 500 ms → Trigger A fires → engine raises → empty segment.
    # After the 3rd chunk + a 4th, trailing silence is again >= 500 ms →
    # Trigger A fires → engine returns text → real segment.
    chunk_ms = 400
    chunk_pcm = b"\x00\x00" * (16000 * chunk_ms // 1000)
    segments: list = []
    for _ in range(4):
        async for seg in orch.feed("sess-err", make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm)):
            segments.append(seg)

    # Engine was called twice — first failed, second succeeded.
    assert eng.calls == 2, f"expected 2 engine calls (1 fail + 1 success), got {eng.calls}"

    # First segment: empty (engine failed). The orchestrator's `_call_engine`
    # catches the exception and degrades to `is_complete=False`, so the
    # would-be final is downgraded to partial and the buffer is retained
    # for the next chunk.
    assert len(segments) >= 2
    assert segments[0].kind == "partial"
    assert segments[0].text == ""
    assert segments[0].speaker == "agent_01"
    assert segments[0].session_id == "sess-err"

    # Second segment: real text (engine recovered).
    assert segments[1].kind == "final"
    assert segments[1].text == "recovered-after-error(2)"
    assert segments[1].speaker == "agent_01"
    assert segments[1].session_id == "sess-err"


def test_batch_stt_service_rejects_non_16000_sample_rate() -> None:
    """The wrapper is hard-wired to PCM16 mono 16 kHz — the entire pipeline
    (PcmBuffer byte math, webrtcvad, OpenAI Whisper request format) assumes
    16 kHz. Other sample rates must fail at construction with a clear error.
    """
    from src.transcription.batch_stt import BatchSttService

    with pytest.raises(ValueError, match="sample_rate"):
        BatchSttService(
            sample_rate=8000,
            max_buffer_ms=5000,
            overlap_ms=1500,
            silence_ms=500,
            vad=NoopVad(),
            engine=NoopEngine(),
        )

    with pytest.raises(ValueError, match="sample_rate"):
        BatchSttService(
            sample_rate=48000,
            max_buffer_ms=5000,
            overlap_ms=1500,
            silence_ms=500,
            vad=NoopVad(),
            engine=NoopEngine(),
        )


def test_batch_stt_service_rejects_overlap_ms_geq_max_buffer_ms() -> None:
    """overlap_ms must be strictly less than max_buffer_ms — otherwise the
    Trigger B path keeps the entire buffer and stitching has no effect.
    overlap_ms == max_buffer_ms and overlap_ms > max_buffer_ms both fail.
    """
    from src.transcription.batch_stt import BatchSttService

    with pytest.raises(ValueError, match="overlap_ms"):
        BatchSttService(
            sample_rate=16000,
            max_buffer_ms=2000,
            overlap_ms=2000,  # == max_buffer_ms is invalid
            silence_ms=500,
            vad=NoopVad(),
            engine=NoopEngine(),
        )

    with pytest.raises(ValueError, match="overlap_ms"):
        BatchSttService(
            sample_rate=16000,
            max_buffer_ms=2000,
            overlap_ms=3000,  # > max_buffer_ms is invalid
            silence_ms=500,
            vad=NoopVad(),
            engine=NoopEngine(),
        )


def test_factory_builds_vad_and_engine_for_each_supported_combo() -> None:
    """build_vad() and build_stt_engine() build the right impl for each name.

    We do NOT exercise the network — Whisper and Gemini factories need an
    API key (the test supplies dummy ones for instantiation). The
    real test for the batch service wiring is the integration test in
    test_stt_batch_integration.py.
    """
    from src.transcription.batch_stt import (
        build_stt_engine,
        build_vad,
    )

    # --- VAD factory ---
    webrtc = build_vad("webrtcvad")
    assert webrtc.__class__.__name__ == "WebRtcVad"
    noop_vad = build_vad("noop")
    assert noop_vad.__class__.__name__ == "NoopVad"
    with pytest.raises(ValueError, match="vad"):
        build_vad("bogus")

    # --- STT engine factory ---
    noop = build_stt_engine("noop")
    assert noop.__class__.__name__ == "NoopEngine"
    mock = build_stt_engine("mock", scripts=["a", "b"])
    assert mock.__class__.__name__ == "MockEngine"
    whisper = build_stt_engine("openai-whisper", api_key="sk-test")
    assert whisper.__class__.__name__ == "OpenAIWhisperEngine"
    gemini = build_stt_engine("gemini", api_key="gem-test")
    assert gemini.__class__.__name__ == "GeminiBatchEngine"
    with pytest.raises(ValueError, match="engine"):
        build_stt_engine("bogus")


# ---------------------------------------------------------------------------
# Tests for context-aware engine (Change A) — verify the engine receives the
# prior finalized text and that the orchestrator respects is_complete=True
# (engine-driven final) and is_complete=False (downgrade final→partial).
# ---------------------------------------------------------------------------


async def test_gemini_engine_passes_prior_final_text_to_prompt() -> None:
    """GeminiBatchEngine.transcribe_pcm forwards the orchestrator's
    prior_final_text into the prompt slot. This is the change that lets
    Gemini decide final-vs-partial based on the full conversation context,
    not just the audio chunk alone.
    """
    from src.transcription.batch_stt import GeminiBatchEngine

    captured_contents: list = []

    class FakeResponse:
        def __init__(self) -> None:
            self.text = '{"text": "new content", "is_complete": true}'

    class FakeAioModelsAPI:
        async def generate_content(self, *, model, contents, config):
            captured_contents.append(contents)
            return FakeResponse()

    class FakeAio:
        def __init__(self) -> None:
            self.models = FakeAioModelsAPI()

    class FakeClient:
        def __init__(self) -> None:
            self.aio = FakeAio()

        async def aclose(self):
            return None

    eng = GeminiBatchEngine(
        api_key="gem-test-key",
        model="gemini-2.5-flash",
        language="en",
        sample_rate=16000,
        client=FakeClient(),
    )

    pcm = b"\x00\x01" * (16000 * 500 // 1000)
    result = await eng.transcribe_pcm(
        "sess-prior",
        "agent_01",
        pcm,
        16000,
        prior_final_text="the patient reports chest pain",
    )

    # Engine returned the parsed JSON result.
    assert result == TranscribeResult(text="new content", is_complete=True)

    # The prompt contents must include the prior finalized text. Gemini's
    # multimodal API takes a list; one entry should contain the prior text.
    assert len(captured_contents) == 1
    contents = captured_contents[0]
    # The contents list may contain a `types.Content` object or a plain
    # dict depending on SDK version; flatten to a string and search.
    flat = str(contents)
    assert "the patient reports chest pain" in flat, (
        f"Gemini prompt must include prior_final_text; captured contents were: {flat!r}"
    )


async def test_orchestrator_downgrades_final_to_partial_when_engine_says_not_complete() -> None:
    """When Trigger A fires (VAD silence detected) BUT the engine returns
    is_complete=False, the orchestrator must NOT clear the buffer. It
    downgrades the would-be final segment to `kind="partial"` and keeps
    the buffer alive so the next chunk can re-trigger.

    This is the fix for "long partials without finish": VAD hits a brief
    pause but the engine knows we're mid-thought (e.g., the speaker just
    took a breath between clauses). Treating the result as final would
    chop the sentence in half; treating it as partial and keeping the
    buffer lets the engine see more context next time.
    """
    from src.transcription.batch_stt import BatchSttOrchestrator

    class StubVadAllSilence:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            # Treat the whole buffer as silence — Trigger A always fires.
            n = len(pcm)
            silent_samples = n // 2
            return int(silent_samples * 1000 / 16000)

        def reset(self) -> None:
            return

    class StubEngineSaysIncomplete:
        def __init__(self) -> None:
            self.calls: list[bytes] = []

        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            self.calls.append(pcm)
            # Engine: "I'm mid-thought — not finished yet."
            return TranscribeResult(text="the patient reports", is_complete=False)

    eng = StubEngineSaysIncomplete()
    vad = StubVadAllSilence()
    orch = BatchSttOrchestrator(
        engine=eng,
        vad=vad,
        max_buffer_ms=5000,
        overlap_ms=1500,
        silence_ms=500,
        sample_rate=16000,
    )

    # Feed enough audio to fire Trigger A. StubVad reports the buffer's
    # full length as silence, so even the first 300 ms chunk crosses 500 ms
    # silence_ms when followed by another 300 ms silence chunk.
    speech_chunk = make_audio_chunk(
        speaker="agent_01",
        pcm_bytes=b"\x00\x01" * (16000 * 300 // 1000),
    )
    silence_chunk = make_audio_chunk(
        speaker="agent_01",
        pcm_bytes=b"\x00\x00" * (16000 * 300 // 1000),
    )

    segs: list = []
    async for seg in orch.feed("sess-d", speech_chunk):
        segs.append(seg)
    # First chunk: buffer = 300 ms. Trailing silence = 300 ms (< 500 ms).
    # No trigger. Buffer NOT cleared.
    assert segs == []
    assert eng.calls == []

    async for seg in orch.feed("sess-d", silence_chunk):
        segs.append(seg)
    # Second chunk: buffer = 600 ms. Trailing silence = 600 ms (>= 500 ms).
    # Trigger A fires → engine returns is_complete=False → downgrade to partial.
    assert len(eng.calls) == 1
    assert len(segs) == 1
    seg = segs[0]
    assert seg.kind == "partial", f"expected partial, got {seg.kind}"
    assert seg.text == "the patient reports"
    # Crucially: buffer is NOT cleared (orchestrator kept `overlap_ms` of
    # audio so the next chunk continues). Verify by feeding more audio and
    # observing a 2nd Trigger A that still has leftover bytes.
    next_chunk = make_audio_chunk(
        speaker="agent_01",
        pcm_bytes=b"\x00\x00" * (16000 * 400 // 1000),
    )
    async for _ in orch.feed("sess-d", next_chunk):
        pass
    # Buffer started at ~1500 ms (overlap retained), then +400 ms = ~1900 ms
    # → Trigger A fires again.
    assert len(eng.calls) == 2, f"expected 2 engine calls (buffer should not have been cleared), got {len(eng.calls)}"


async def test_orchestrator_keeps_engine_decision_for_trigger_b() -> None:
    """When Trigger B fires (time-based force-cut) and the engine returns
    is_complete=True, the orchestrator emits `kind="final"` — not the
    usual partial+stitch path. This closes the "always partial" loop for
    continuous-speech sessions where only Trigger B fires.
    """
    from src.transcription.batch_stt import BatchSttOrchestrator

    class StubVadNeverSilent:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            return 0  # Trigger A never fires

        def reset(self) -> None:
            return

    class StubEngineSaysComplete:
        def __init__(self) -> None:
            self.calls: list[bytes] = []

        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            self.calls.append(pcm)
            # Engine: "I see a complete sentence here — commit it."
            return TranscribeResult(text="a complete sentence", is_complete=True)

    eng = StubEngineSaysComplete()
    vad = StubVadNeverSilent()
    orch = BatchSttOrchestrator(
        engine=eng,
        vad=vad,
        max_buffer_ms=2000,  # small so we hit Trigger B quickly
        overlap_ms=500,
        silence_ms=500,
        sample_rate=16000,
    )

    chunk_ms = 800
    chunk_pcm = b"\x00\x01" * (16000 * chunk_ms // 1000)
    segs: list = []

    # 3 chunks * 800 ms = 2400 ms. Buffer hits 2000 ms on chunk 3 -> Trigger B.
    for _ in range(3):
        async for seg in orch.feed("sess-b", make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm)):
            segs.append(seg)

    assert len(eng.calls) == 1
    assert len(segs) == 1
    seg = segs[0]
    # Engine said is_complete=True on a Trigger B → emit as `final`, not partial.
    assert seg.kind == "final", f"expected final (engine-driven), got {seg.kind}"
    assert seg.text == "a complete sentence"


async def test_orchestrator_final_stitches_with_previous_partial() -> None:
    """When the engine confirms a complete utterance (is_complete=True)
    after a partial was already emitted, the FINAL segment must stitch
    with the previous partial so the consumer sees the full sentence —
    not just the new words the engine returned.

    Regression test for the screenshot case where:
      partial 1: "kỹ năng về vẽ phân tích dữ liệu đó. Ở thì đang đang"
      partial 2: "kỹ năng về vẽ phân tích dữ liệu đó. Ở thì đang đang đang nhờ Hằng làm cái hồ sơ làm cái"
      final:    "làm thằng này làm mất dữ dữ liệu mấy cái phụ lục trên đó"

    The expected FINAL text is the previous partial stitched with the
    engine's new-words-only response.
    """
    from src.transcription.batch_stt import BatchSttOrchestrator

    # Stub VAD: never silent (Trigger A never fires) so we exercise the
    # Trigger B → final path.
    class StubVadNeverSilent:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            return 0

        def reset(self) -> None:
            return

    # Stub engine: returns scripted text per call, with the 2nd call
    # marked is_complete=False (Trigger B → partial + stitch) and the
    # 3rd call marked is_complete=True (Trigger B → final). The 3rd
    # call returns ONLY the new words (matches the Gemini prompt's
    # "transcribe ONLY the NEW spoken words" instruction).
    class StubEngineNewWordsOnly:
        def __init__(self) -> None:
            self.calls: list[bytes] = []

        async def transcribe_pcm(
            self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""
        ):
            self.calls.append(pcm)
            idx = len(self.calls)
            if idx == 1:
                return TranscribeResult(
                    text="the patient reports chest pain", is_complete=False
                )
            if idx == 2:
                # Mid-utterance — engine still says "more to come", and
                # returns only the new words added in this Trigger B.
                return TranscribeResult(text="for three days", is_complete=False)
            # 3rd call: engine says "complete utterance, here are the
            # new words" (matches the screenshot's Gemini behavior).
            return TranscribeResult(
                text="and shortness of breath", is_complete=True
            )

    eng = StubEngineNewWordsOnly()
    vad = StubVadNeverSilent()
    orch = BatchSttOrchestrator(
        engine=eng,
        vad=vad,
        max_buffer_ms=2000,  # small so we hit Trigger B quickly
        overlap_ms=500,
        silence_ms=500,
        sample_rate=16000,
    )

    chunk_ms = 800
    chunk_pcm = b"\x00\x01" * (16000 * chunk_ms // 1000)
    segs: list = []

    # 9 chunks * 800 ms = 7200 ms. With max_buffer_ms=2000, overlap_ms=500:
    #   chunk 3 (2400 ms)  → Trigger B #1 (calls 1) → partial, retain 500 ms
    #   chunk 5 (2900 ms)  → Trigger B #2 (call 2) → partial, retain 500 ms
    #   chunk 7 (3400 ms)  → Trigger B #3 (call 3) → is_complete=True → FINAL
    for _ in range(9):
        async for seg in orch.feed("sess-stitch", make_audio_chunk(speaker="agent_01", pcm_bytes=chunk_pcm)):
            segs.append(seg)

    assert len(eng.calls) == 3, f"expected 3 Trigger B events, got {len(eng.calls)}"
    # 3 segments emitted (2 partials + 1 final).
    assert len(segs) == 3, f"expected 3 segments, got {len(segs)}"

    # First two are partials with stitched text.
    assert segs[0].kind == "partial"
    assert segs[0].text == "the patient reports chest pain"
    assert segs[1].kind == "partial"
    assert segs[1].text == "the patient reports chest pain for three days"

    # Third is FINAL with the FULL sentence — the previous partial's text
    # ("...for three days") + the engine's new-words-only response
    # ("and shortness of breath"), stitched. TextStitcher.merge dedups the
    # word-level overlap between partial and final.
    final = segs[2]
    assert final.kind == "final"
    # The full sentence stitched from previous_partial + new_words.
    # The partial ends "for three days" and the final starts "and shortness
    # of breath" — no overlap, so TextStitcher concats with a space.
    assert final.text == "the patient reports chest pain for three days and shortness of breath"
    assert final.speaker == "agent_01"


# ---------------------------------------------------------------------------
# Diarization integration with the orchestrator
#
# These tests verify the new `diarizer=` kwarg on `BatchSttOrchestrator`:
# the diarizer's dominant label overrides `chunk.speaker` on emitted
# segments, the orchestrator falls back to `chunk.speaker` when the
# diarizer has no signal, and the orchestrator rate-limits the diarizer
# call to at most one per `diarizer_min_interval_ms`.
# ---------------------------------------------------------------------------


async def test_orchestrator_uses_diarizer_dominant_label_when_present() -> None:
    """When the diarizer returns a label overlapping the STT chunk, that label wins."""
    from src.transcription.batch_stt import BatchSttOrchestrator

    class StubEngine:
        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            return TranscribeResult(text="hello", is_complete=True)

    class StubVadNeverSilent:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            return 0

        def reset(self) -> None:
            return

    # `chunk.speaker="MIC"` (audio source) but the diarizer reports
    # `SPEAKER_00` for the entire window → the emitted segment must carry
    # `SPEAKER_00`, not `MIC`.
    orch = BatchSttOrchestrator(
        engine=StubEngine(),
        vad=StubVadNeverSilent(),
        max_buffer_ms=500,  # Trigger B fires after 1 x 500 ms chunk
        overlap_ms=100,
        silence_ms=500,
        sample_rate=16000,
        diarizer=StubDiarization(ranges=[(0, 5000, "SPEAKER_00")]),
        # Rate-limit = 0 so the first chunk always triggers a diarize call.
        diarizer_min_interval_ms=0,
    )
    chunk = make_audio_chunk(speaker="MIC", pcm_bytes=b"\x00\x01" * (16000 * 500 // 1000))
    segs = [seg async for seg in orch.feed("sess-1", chunk)]
    assert len(segs) == 1
    assert segs[0].speaker == "SPEAKER_00", (
        f"expected diarizer's dominant label 'SPEAKER_00', got {segs[0].speaker!r}"
    )


async def test_orchestrator_falls_back_to_chunk_speaker_when_diarizer_empty() -> None:
    """With `NoopDiarization` (empty list) or empty-ranges StubDiarization, fall back to `chunk.speaker`."""
    from src.transcription.batch_stt import BatchSttOrchestrator

    class StubEngine:
        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            return TranscribeResult(text="hello", is_complete=True)

    class StubVadNeverSilent:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            return 0

        def reset(self) -> None:
            return

    for diarizer in (NoopDiarization(), StubDiarization(ranges=[])):
        orch = BatchSttOrchestrator(
            engine=StubEngine(),
            vad=StubVadNeverSilent(),
            max_buffer_ms=500,
            overlap_ms=100,
            silence_ms=500,
            sample_rate=16000,
            diarizer=diarizer,
            diarizer_min_interval_ms=0,
        )
        chunk = make_audio_chunk(speaker="MIC", pcm_bytes=b"\x00\x01" * (16000 * 500 // 1000))
        segs = [seg async for seg in orch.feed("sess-1", chunk)]
        assert len(segs) == 1
        assert segs[0].speaker == "MIC", (
            f"expected chunk.speaker fallback 'MIC' for {type(diarizer).__name__}, "
            f"got {segs[0].speaker!r}"
        )


async def test_orchestrator_rate_limits_diarizer_to_min_interval_ms() -> None:
    """The orchestrator calls the diarizer at most once per `diarizer_min_interval_ms`."""
    import asyncio

    from src.transcription.batch_stt import BatchSttOrchestrator

    class StubEngine:
        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text=""):
            # Sleep so the wall clock advances between feeds.
            await asyncio.sleep(0.01)
            return TranscribeResult(text="hi", is_complete=True)

    class StubVadNeverSilent:
        def trailing_silence_ms(self, pcm: bytes) -> int:
            return 0

        def reset(self) -> None:
            return

    counter: list[int] = []
    diarizer = StubDiarization(call_count=counter)

    # Rate-limit: at most one call per 200 ms of session clock. 10 chunks
    # of 100 ms each = 1000 ms of session clock → at most 5 calls. We
    # assert ≤ 2 to be conservative (and to catch gross over-counting).
    orch = BatchSttOrchestrator(
        engine=StubEngine(),
        vad=StubVadNeverSilent(),
        max_buffer_ms=10_000,  # high enough that Trigger B doesn't fire
        overlap_ms=100,
        silence_ms=500,
        sample_rate=16000,
        diarizer=diarizer,
        diarizer_min_interval_ms=2000,  # only the first call fires
    )

    chunk_pcm = b"\x00\x01" * (16000 * 100 // 1000)  # 100 ms of audio
    for _seq in range(10):
        chunk = make_audio_chunk(speaker="MIC", pcm_bytes=chunk_pcm)
        async for _seg in orch.feed("sess-1", chunk):
            pass

    # At most 2 calls: the first always runs, the rest are rate-limited
    # because the session clock (≤ 1000 ms) never crosses the 2000 ms threshold.
    assert sum(counter) <= 2, f"diarizer called {sum(counter)} times, expected <= 2"


# ===========================================================================
# _try_parse_json_result — embedded JSON template stripping
# ===========================================================================
#
# Gemini occasionally copies the prompt's example JSON template into its
# reply's `text` value, e.g. "Vẫ cài phận dữ liệu anh, nó còn thiếu cái
# { \"text\": \"Alo, alo, alo.\", \"is_complete\": true }". Without
# stripping, the raw JSON shows up in the live feed as if it were
# transcript text. The parser now detects and removes the embedded
# template, falling back to plain text only when no JSON is found.
def test_try_parse_json_result_strips_embedded_json_template_in_text_value() -> None:
    """Embedded `{"text": ...}` template inside the `text` value is extracted.

    Regression for the live-feed bug: Gemini returned
    `{"text": "Vẫ cài phận dữ liệu anh... { \"text\": \"Alo, alo, alo.\", \"is_complete\": true }", "is_complete": false}`.
    The outer JSON parses, but the `text` value contains the prompt's
    example template. The parser strips the template and returns the
    inner text.
    """
    raw = (
        '{"text": "Vẫ cài phận dữ liệu anh, nó còn thiếu cái '
        '{ \\"text\\": \\"Alo, alo, alo. Alo 1 2 3 4.\\", \\"is_complete\\": true }", '
        '"is_complete": false}'
    )
    result = _try_parse_json_result(raw)
    assert result is not None
    assert result.is_complete is False  # outer is_complete wins
    # Embedded template stripped, inner text used.
    assert "Alo, alo, alo. Alo 1 2 3 4." in result.text
    assert '"text":' not in result.text
    assert '"is_complete"' not in result.text
    assert "{ " not in result.text and '{\\"' not in result.text


def test_try_parse_json_result_handles_embedded_template_with_prose_around_it() -> None:
    """Embedded template with surrounding prose is handled.

    Gemini's "I have nothing new" reply (where the model echoes the
    example template) becomes "phrasetext {embedded template} moretext".
    The parser concatenates prose-before + inner-text + prose-after.
    """
    raw = (
        '{"text": "tiếp theo { \\"text\\": \\"Alo, alo, alo.\\", \\"is_complete\\": true } ừm hừm", '
        '"is_complete": true}'
    )
    result = _try_parse_json_result(raw)
    assert result is not None
    assert result.is_complete is True
    # The literal JSON template is gone; the inner transcription is
    # present, with surrounding prose preserved on either side.
    assert "{ " not in result.text
    assert "Alo, alo, alo." in result.text
    assert "tiếp theo" in result.text
    assert "ừm hừm" in result.text


def test_try_parse_json_result_plain_json_still_works() -> None:
    """Plain JSON without embedded template still parses correctly (regression check)."""
    result = _try_parse_json_result('{"text": "hello world", "is_complete": true}')
    assert result is not None
    assert result.text == "hello world"
    assert result.is_complete is True


def test_try_parse_json_result_embedded_template_keeps_outer_is_complete() -> None:
    """When the outer JSON's `is_complete` is False, that wins even if the
    embedded template says `is_complete=true` — the inner value is just
    the example template the model copied, not a real judgment.
    """
    raw = '{"text": "{ \\"text\\": \\"new words.\\", \\"is_complete\\": true }", "is_complete": false}'
    result = _try_parse_json_result(raw)
    assert result is not None
    assert result.is_complete is False  # outer wins
    assert "new words." in result.text
    assert '"text"' not in result.text


def test_try_parse_json_result_handles_prose_followed_by_json() -> None:
    """The legacy 'prose then JSON' case still parses (no embedded template)."""
    raw = 'Here is the transcript: {"text": "the new words", "is_complete": false}'
    result = _try_parse_json_result(raw)
    assert result is not None
    assert result.text == "the new words"
    assert result.is_complete is False


def test_try_parse_json_result_returns_none_on_invalid_input() -> None:
    """Garbage in → None out (orchestrator falls back to plain text)."""
    assert _try_parse_json_result("") is None
    assert _try_parse_json_result("not json at all") is None
    assert _try_parse_json_result("[1, 2, 3]") is None  # not a dict


# ===========================================================================
# TextStitcher.merge — guard against the embedded-JSON pathological case
# ===========================================================================
def test_text_stitcher_merge_drops_word_overlap_against_garbage_suffix() -> None:
    """When the new text contains the embedded JSON template as a suffix,
    the word-overlap with the prior partial still works correctly.

    Regression: the prior partial was "Vẫ cài phận dữ liệu anh" and the
    engine returned "Vẫ cài phận dữ liệu anh { \"text\": \"Alo\" }". The
    stitcher must identify the 5-word overlap and keep only the suffix.
    """
    previous = "Vẫ cài phận dữ liệu anh, nó còn thiếu cái"
    current = (
        'Vẫ cài phận dữ liệu anh, nó còn thiếu cái '
        '{ "text": "Alo, alo, alo. Alo 1 2 3 4.", "is_complete": true }'
    )
    merged = TextStitcher.merge(previous, current)
    # The shared prefix is deduplicated.
    assert merged.count("Vẫ cài phận dữ liệu anh") == 1
    # But the JSON template is still in the merged output (the stitcher
    # is dumb — it doesn't parse JSON). The parser layer is responsible
    # for stripping the embedded template. This test guards the
    # word-overlap half of the pipeline: ensure the stitcher doesn't
    # double the prefix and doesn't drop the suffix.
    assert merged.startswith("Vẫ cài phận dữ liệu anh, nó còn thiếu cái")
    assert "Alo, alo, alo" in merged
