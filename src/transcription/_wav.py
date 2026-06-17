"""PCM16-mono-16kHz WAV helpers for tests and replays.

The integration tests push synthesized 1-second silent WAVs through the
real pipeline (broker → SttWorker → DeepgramSttService, with the WS
monkey-patched). `iter_pcm_chunks` slices the WAV into ~100 ms PCM
chunks tagged with `is_final` on the last one, so the downstream code
sees the same shape it would from a live mic.

This module is intentionally tiny — production code never reads WAVs.
"""

from __future__ import annotations

import io
import wave
from collections.abc import Iterator


def iter_pcm_chunks(
    wav_bytes: bytes, chunk_ms: int = 100
) -> Iterator[tuple[bytes, bool]]:
    """Yield `(pcm_bytes, is_final)` slices of a WAV file.

    Assumes the WAV is 16-bit mono PCM; the caller is expected to have
    produced it via `wave` or a similar tool. The last chunk in the
    stream is flagged `is_final=True` so the STT service knows to flush.
    """
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        assert w.getsampwidth() == 2, "expected 16-bit samples"
        assert w.getnchannels() == 1, "expected mono"
        sample_rate = w.getframerate()
        frames_per_chunk = max(1, sample_rate * chunk_ms // 1000)
        raw = w.readframes(w.getnframes())

    total_chunks = max(1, (len(raw) // 2 + frames_per_chunk - 1) // frames_per_chunk)
    for i in range(total_chunks):
        start = i * frames_per_chunk * 2
        end = min(len(raw), start + frames_per_chunk * 2)
        chunk = raw[start:end]
        is_final = i == total_chunks - 1
        yield chunk, is_final