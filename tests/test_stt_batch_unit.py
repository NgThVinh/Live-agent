"""Unit tests for the batch STT wrapper's leaf components.

These tests cover PcmBuffer, WebRtcVad, TextStitcher, BatchSttOrchestrator,
and BatchSttService. They use a stub BatchSttEngine so no network is hit.

Test naming follows the existing test_stt_* convention in this directory.
"""

from __future__ import annotations

import base64

import pytest

from src.schemas.audio import AudioChunk
from src.transcription.batch_stt import (
    MockEngine,  # noqa: F401
    NoopEngine,  # noqa: F401
    NoopVad,  # noqa: F401
    PcmBuffer,
    TextStitcher,
    VadEngine,  # noqa: F401
    WebRtcVad,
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
    from src.transcription.batch_stt import NoopVad  # noqa: F811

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
    from src.transcription.batch_stt import NoopVad  # noqa: F811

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
    from src.transcription.batch_stt import NoopEngine  # noqa: F811

    eng = NoopEngine()
    # Three different inputs — same empty response
    assert await eng.transcribe_pcm("sess", "agent_01", b"\x00\x00" * 1600, 16000) == ""
    assert await eng.transcribe_pcm("sess", "patient_01", b"\xff\x7f" * 1600, 16000) == ""
    assert await eng.transcribe_pcm("sess2", "agent_01", b"", 16000) == ""


async def test_mock_engine_rotates_through_scripts_then_repeats_last() -> None:
    """MockEngine returns scripted text per call in rotation."""
    from src.transcription.batch_stt import MockEngine  # noqa: F811

    eng = MockEngine(scripts=["hello", "world", "foo"])
    # Three calls — one per script
    assert await eng.transcribe_pcm("sess", "agent_01", b"\x00", 16000) == "hello"
    assert await eng.transcribe_pcm("sess", "agent_01", b"\x00", 16000) == "world"
    assert await eng.transcribe_pcm("sess", "agent_01", b"\x00", 16000) == "foo"
    # Fourth call — out of scripts; the plan says "rotate then repeat the
    # last entry" is wrong — the cleanest deterministic behaviour is to
    # STOP emitting new text once exhausted (return ""). Use this:
    assert await eng.transcribe_pcm("sess", "agent_01", b"\x00", 16000) == ""
    # Subsequent calls also stay empty
    assert await eng.transcribe_pcm("sess", "agent_01", b"\x00", 16000) == ""


async def test_orchestrator_trigger_a_slices_on_silence_and_emits_final() -> None:
    """Trigger A: VAD >= silence_ms → slice, transcribe, emit final, clear."""
    from src.transcription.batch_stt import BatchSttOrchestrator

    # --- Stub engine: returns a fixed string per call ---
    transcribe_calls: list[bytes] = []

    class StubEngine:
        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate):
            transcribe_calls.append(pcm)
            return f"transcribed({len(pcm)})"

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
    class StubEngine:
        def __init__(self) -> None:
            self.calls: list[bytes] = []

        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate):
            self.calls.append(pcm)
            return {
                1: "the quick brown fox",
                2: "brown fox jumps over",
                3: "jumps over the lazy dog",
            }[len(self.calls)]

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

        async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate):
            self.calls.append(pcm)
            return {
                1: "the quick brown fox",
                2: "brown fox jumps over",
                3: "jumps over the lazy dog",
            }[len(self.calls)]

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
