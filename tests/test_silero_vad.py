"""Unit tests for `SileroVad` — the opt-in `silero-vad` `VadEngine` implementation.

These tests use synthetic PCM synthesized in-process (no external fixtures):
  * Silence = int16 zeros
  * Speech  = vowel-like harmonic signal (130 Hz fundamental + 7 harmonics,
              5 Hz amplitude modulation, amp=0.9). Empirically produces
              speech probabilities ≥ 0.95 from Silero VAD v5.

Skipped automatically if `silero-vad` is not installed (the dep is opt-in
via the `[project.dependencies]` entry but tests must not hard-require it).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

# Skip the whole module if silero-vad is missing — the test must not hard-require
# an optional backend.
pytest.importorskip("silero_vad", reason="silero-vad not installed; skipping SileroVad tests")

from src.transcription.silero_vad import SileroVad

# ---------------------------------------------------------------------------
# Audio synthesis helpers
# ---------------------------------------------------------------------------

SR = 16000
CHUNK_SAMPLES = 512  # 32 ms @ 16 kHz — Silero v5 contract
CHUNK_MS = 32


def _silence(duration_s: float) -> bytes:
    """PCM16 mono silence."""
    n = int(SR * duration_s)
    return np.zeros(n, dtype=np.int16).tobytes()


def _vowel(duration_s: float, amp: float = 0.9) -> bytes:
    """Vowel-like harmonic signal. amp ≈ 0.9 → Silero prob ≥ 0.95."""
    t = np.arange(int(SR * duration_s)) / SR
    # 5 Hz amplitude envelope to simulate syllable rate.
    mod = 0.5 + 0.5 * np.sin(2 * math.pi * 5.0 * t)
    fundamental = 130.0  # male voice
    harmonics = [1, 2, 3, 4, 5, 6, 7]
    weights = [1.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05]
    sig = np.zeros_like(t)
    for h, w in zip(harmonics, weights, strict=True):
        sig += w * np.sin(2 * math.pi * fundamental * h * t)
    sig = sig / np.max(np.abs(sig)) * amp * mod
    return (sig * 32767).astype(np.int16).tobytes()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def vad() -> SileroVad:
    return SileroVad(threshold=0.5, sample_rate=SR)


# ---------------------------------------------------------------------------
# Contract tests
# ---------------------------------------------------------------------------


def test_empty_buffer_returns_zero(vad: SileroVad) -> None:
    assert vad.trailing_silence_ms(b"") == 0


def test_buffer_shorter_than_one_chunk_returns_zero(vad: SileroVad) -> None:
    # 16 bytes = 8 ms — less than one 32 ms chunk.
    assert vad.trailing_silence_ms(b"\x00" * 16) == 0


def test_all_silence_returns_full_duration(vad: SileroVad) -> None:
    pcm = _silence(1.0)
    result = vad.trailing_silence_ms(pcm)
    # 1.0 s = 31 full chunks (each 32 ms = 1024 bytes). Allow ±1 chunk for the
    # bytes-truncated-to-whole-chunk-boundary rounding.
    assert abs(result - 1000) <= CHUNK_MS, f"expected ~1000 ms, got {result}"


def test_all_speech_returns_zero(vad: SileroVad) -> None:
    # 1.0 s of vowel — reverse walk hits speech on the very first chunk.
    pcm = _vowel(1.0)
    result = vad.trailing_silence_ms(pcm)
    assert result == 0, f"expected 0 ms trailing silence for all-speech, got {result}"


def test_trailing_silence_mixed_buffer(vad: SileroVad) -> None:
    # 200 ms vowel + 150 ms silence. We expect 3-4 chunks of trailing
    # silence (~96-128 ms). The exact count depends on whether the chunk
    # at the speech/silence boundary inherits enough LSTM context to be
    # classified as speech — both interpretations are valid for a
    # streaming VAD, and Silero/WebRtcVad agree within 1 chunk on this
    # input (see `test_parity_with_webrtcvad_on_synthetic_input`).
    pcm = _vowel(0.200) + _silence(0.150)
    result = vad.trailing_silence_ms(pcm)
    assert 3 * CHUNK_MS <= result <= 4 * CHUNK_MS, f"expected 96-128 ms trailing silence, got {result}"


def test_trailing_speech_mixed_buffer(vad: SileroVad) -> None:
    # 100 ms silence + 200 ms vowel → reverse walk ends in vowel; trailing
    # silence should be < 100 ms (≤ 3 chunks worth).
    pcm = _silence(0.100) + _vowel(0.200)
    result = vad.trailing_silence_ms(pcm)
    assert result < 100, f"expected <100 ms trailing silence, got {result}"


def test_reset_does_not_crash_and_subsequent_call_works(vad: SileroVad) -> None:
    # First, classify an all-vowel buffer (no silence).
    pcm = _vowel(0.300)
    vad.trailing_silence_ms(pcm)
    # Then reset.
    vad.reset()
    # Subsequent call must still work and return a sane value.
    result = vad.trailing_silence_ms(_silence(0.5))
    assert abs(result - 500) <= CHUNK_MS, f"expected ~500 ms after reset, got {result}"


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


def test_invalid_threshold_too_low_raises() -> None:
    with pytest.raises(ValueError, match="threshold"):
        SileroVad(threshold=-0.1)


def test_invalid_threshold_too_high_raises() -> None:
    with pytest.raises(ValueError, match="threshold"):
        SileroVad(threshold=1.5)


def test_invalid_sample_rate_raises() -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        SileroVad(sample_rate=22050)


def test_threshold_zero_and_one_are_valid() -> None:
    """Boundary values must be accepted."""
    SileroVad(threshold=0.0)
    SileroVad(threshold=1.0)


def test_supported_sample_rates_accepted() -> None:
    SileroVad(sample_rate=8000)
    SileroVad(sample_rate=16000)


# ---------------------------------------------------------------------------
# Parity test against WebRtcVad on identical synthetic input
# ---------------------------------------------------------------------------


def test_parity_with_webrtcvad_on_synthetic_input() -> None:
    """Both VADs should agree on the trailing-silence duration of a synthetic
    buffer within ±50 ms (one and a half chunks)."""
    from src.transcription.batch_stt import WebRtcVad

    silero = SileroVad(threshold=0.5, sample_rate=SR)
    webrtc = WebRtcVad(aggressiveness=2, sample_rate=SR)

    # Vowel then silence — both should report trailing silence ≥ 4 chunks.
    pcm = _vowel(0.200) + _silence(0.300)
    s_result = silero.trailing_silence_ms(pcm)
    w_result = webrtc.trailing_silence_ms(pcm)
    assert abs(s_result - w_result) <= 50, f"Silero={s_result}ms vs WebRtc={w_result}ms disagree by > 50 ms"


# ---------------------------------------------------------------------------
# VadEngine protocol conformance (duck-typed check)
# ---------------------------------------------------------------------------


def test_implements_vadengine_protocol() -> None:
    """SileroVad exposes the two methods the orchestrator calls."""
    from src.transcription.batch_stt import VadEngine

    vad = SileroVad()
    assert isinstance(vad, VadEngine), "SileroVad must satisfy the VadEngine Protocol"
