"""Unit tests for the batch STT wrapper's leaf components.

These tests cover PcmBuffer, WebRtcVad, TextStitcher, BatchSttOrchestrator,
and BatchSttService. They use a stub BatchSttEngine so no network is hit.

Test naming follows the existing test_stt_* convention in this directory.
"""

from __future__ import annotations

import pytest

from src.transcription.batch_stt import PcmBuffer, WebRtcVad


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
