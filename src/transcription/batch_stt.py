"""Simulated streaming STT wrapper — Hybrid Chunking Algorithm.

This module wraps a non-streaming batch STT API (default: OpenAI
`whisper-1`) in a simulated-streaming loop. It composes:

  * `PcmBuffer`        — time-indexed raw PCM16 buffer
  * `WebRtcVad`        — trailing-silence detector (local webrtcvad)
  * `TextStitcher`     — word-level overlap dedup for partial stitching
  * `BatchSttEngine`   — Protocol; swap any batch STT backend in
  * `OpenAIWhisperEngine` — default `whisper-1` impl
  * `BatchSttOrchestrator` — the chunking + dispatch state machine
  * `BatchSttService`  — the `SttService` adapter

Trigger A (VAD-driven): if VAD detects >= `silence_ms` of trailing silence,
slice the buffer, send to the engine, emit a `kind="final"` segment, clear.
Trigger B (time-based): if the buffer reaches `max_buffer_ms` without a
silence, force-cut, send to the engine, stitch the overlap, emit a
`kind="partial"` segment, keep the last `overlap_ms` in the buffer.

See the project plan for the full algorithm spec.
"""

from __future__ import annotations


class PcmBuffer:
    """Stateful PCM16-mono byte buffer indexed by milliseconds.

    Time is indexed by sample frames (2 bytes/frame) to avoid floating
    point drift. Bytes appended must match the configured `sample_rate`
    semantics; the class does not transcode.

    Args:
        sample_rate: Hz. Used to convert byte length to milliseconds.
        frame_duration_ms: whole-frame boundary for `keep_last_ms`.
            Defaults to 30 (matches webrtcvad's largest frame size).
    """

    def __init__(self, sample_rate: int = 16000, *, frame_duration_ms: int = 30) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if frame_duration_ms <= 0:
            raise ValueError(f"frame_duration_ms must be positive, got {frame_duration_ms}")
        self._sample_rate = sample_rate
        self._bytes_per_ms = sample_rate * 2 / 1000  # mono PCM16 = 2 bytes/sample
        self._frame_bytes = round(sample_rate * 2 * frame_duration_ms / 1000)
        self._data = bytearray()

    def append(self, pcm: bytes) -> None:
        """Append raw PCM bytes. The only method that extends the buffer."""
        self._data.extend(pcm)

    def duration_ms(self) -> int:
        """Current buffer duration in milliseconds (integer, floored)."""
        return int(len(self._data) / self._bytes_per_ms)

    def slice(self, start_ms: int = 0, end_ms: int | None = None) -> bytes:
        """Return bytes in [start_ms, end_ms). If `end_ms` is None, slices to current end."""
        if start_ms < 0:
            raise ValueError(f"start_ms must be >= 0, got {start_ms}")
        if end_ms is not None and end_ms < start_ms:
            raise ValueError(f"end_ms ({end_ms}) must be >= start_ms ({start_ms})")
        start_byte = int(start_ms * self._bytes_per_ms)
        end_byte = len(self._data) if end_ms is None else int(end_ms * self._bytes_per_ms)
        return bytes(self._data[start_byte:end_byte])

    def keep_last_ms(self, n: int) -> bytes:
        """Drop everything but the last `n` ms; return the dropped prefix.

        Rounds the dropped boundary DOWN to the nearest whole frame
        (configurable via `frame_duration_ms`) so we never cut a sample.
        If `n` >= current duration, no bytes are dropped and an empty
        bytes object is returned.
        """
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        keep_bytes = int(n * self._bytes_per_ms)
        # Round down to whole-frame boundary
        if self._frame_bytes > 0:
            keep_bytes = (keep_bytes // self._frame_bytes) * self._frame_bytes
        if keep_bytes >= len(self._data):
            return b""
        drop_count = len(self._data) - keep_bytes
        dropped = bytes(self._data[:drop_count])
        del self._data[:drop_count]
        return dropped

    def clear(self) -> None:
        """Empty the buffer."""
        self._data.clear()

    def snapshot(self) -> bytes:
        """Return a copy of the current contents (does not empty)."""
        return bytes(self._data)


__all__ = ["PcmBuffer"]
