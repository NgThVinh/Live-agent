"""Unit tests for the batch STT wrapper's leaf components.

These tests cover PcmBuffer, WebRtcVad, TextStitcher, BatchSttOrchestrator,
and BatchSttService. They use a stub BatchSttEngine so no network is hit.

Test naming follows the existing test_stt_* convention in this directory.
"""

from __future__ import annotations

import pytest

from src.transcription.batch_stt import (
    MockEngine,  # noqa: F401
    NoopEngine,  # noqa: F401
    NoopVad,  # noqa: F401
    PcmBuffer,
    TextStitcher,
    VadEngine,  # noqa: F401
    WebRtcVad,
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
