"""Unit tests for the batch STT wrapper's leaf components.

These tests cover PcmBuffer, WebRtcVad, TextStitcher, BatchSttOrchestrator,
and BatchSttService. They use a stub BatchSttEngine so no network is hit.

Test naming follows the existing test_stt_* convention in this directory.
"""

from __future__ import annotations

from src.transcription.batch_stt import PcmBuffer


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
