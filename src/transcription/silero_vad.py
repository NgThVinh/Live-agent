"""Silero VAD v5 — opt-in `VadEngine` implementation.

Implements the `VadEngine` Protocol from `batch_stt.py` using the ONNX-runtime
build of Silero VAD (https://github.com/snakers4/silero-vad). Silero is a small
neural VAD (~2 MB ONNX) that significantly outperforms energy-based VADs like
`webrtcvad` on noisy clinical audio (breathing, HVAC, monitor beeps).

Usage:
    from src.transcription.silero_vad import SileroVad

    vad = SileroVad(threshold=0.5, sample_rate=16000)
    ms = vad.trailing_silence_ms(buffer)

Selection at runtime is driven by `STT_BATCH_VAD=silero` in `.env`; webrtcvad
stays the default for backwards compatibility.

Contract parity with `WebRtcVad`:
  * `trailing_silence_ms(pcm) -> int` walks the supplied PCM16 mono buffer in
    fixed-size chunks from the back, counting trailing non-speech duration
    in milliseconds. Buffers are truncated to a whole-chunk boundary before
    processing (rounds down).
  * `reset()` drops the model's internal LSTM state so the next call is
    independent of previous ones.

Differences from `WebRtcVad`:
  * Chunk size is 512 samples @ 16 kHz = 32 ms (Silero v5 contract). 256
    samples @ 8 kHz = 32 ms at 8 kHz.
  * Speech classification is a probability (`0.0`-`1.0`) compared against
    `threshold`, not a binary frame-level decision.
  * Silero's input is a `torch.Tensor` of shape `(1, num_samples)` - even
    though inference runs through onnxruntime, the input/output are torch
    tensors. We convert PCM16 int16 -> float32 in [-1, 1] before wrapping.

Lazy import: `silero_vad` is only imported inside `__init__`, so projects
that don't select this backend don't pay the import cost.
"""

from __future__ import annotations

import numpy as np

from src.transcription.batch_stt import VadEngine

__all__ = ["SileroVad"]


class SileroVad:
    """Trailing-silence detector backed by Silero VAD v5 (ONNX)."""

    _CHUNK_SAMPLES = 512  # 32 ms @ 16 kHz (Silero v5 contract)
    _SUPPORTED_SAMPLE_RATES = (8000, 16000)

    def __init__(
        self,
        threshold: float = 0.5,
        sample_rate: int = 16000,
    ) -> None:
        if sample_rate not in self._SUPPORTED_SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {self._SUPPORTED_SAMPLE_RATES}, got {sample_rate}")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")
        # Lazy import — only required when this backend is selected. The
        # ONNX build is chosen to avoid pulling torch into the runtime path
        # (silero-vad declares torch as a dep, but we never call it).
        from silero_vad import load_silero_vad  # type: ignore[import-untyped]

        self._model = load_silero_vad(onnx=True)
        self._threshold = threshold
        self._sample_rate = sample_rate
        self._chunk_bytes = self._CHUNK_SAMPLES * 2  # PCM16 → 2 bytes/sample

    @property
    def chunk_ms(self) -> int:
        """Milliseconds per inference chunk (32 ms at any supported rate)."""
        return (self._CHUNK_SAMPLES * 1000) // self._sample_rate

    def trailing_silence_ms(self, pcm: bytes) -> int:
        """Return ms of silence at the END of `pcm`. 0 = all speech.

        Silero is a streaming LSTM model: each chunk's classification is
        more accurate when it sees the previous chunk as context. So we walk
        the buffer in `chunk_ms`-sized chunks **forward** through time,
        collecting per-chunk probabilities, then count trailing chunks
        (from the end) whose probability is below `threshold`.

        Buffers whose byte length is not a multiple of `2 * _CHUNK_SAMPLES`
        are truncated to a whole-chunk boundary (rounds down).

        Stateless contract: `reset_states()` is called at the start of every
        `trailing_silence_ms` call so the result is independent of any
        previous calls. Within a single call the LSTM state IS preserved
        across chunks — that's what makes per-chunk classification accurate.
        """
        if not pcm:
            return 0
        usable = (len(pcm) // self._chunk_bytes) * self._chunk_bytes
        if usable == 0:
            return 0
        # Reset model state for stateless contract parity with WebRtcVad:
        # each `trailing_silence_ms` call is independent of previous ones.
        self._model.reset_states()
        n_chunks = usable // self._chunk_bytes
        # Forward walk — preserves Silero's streaming LSTM semantics so
        # each chunk (except the very first) sees the previous chunk as
        # 64-sample context. Walking in reverse would cold-start every
        # chunk in time-order, which under-classifies the trailing tail.
        import torch  # lazy — silero-vad pulls torch transitively.

        probs: list[float] = []
        for i in range(n_chunks):
            start = i * self._chunk_bytes
            frame_int16 = pcm[start : start + self._chunk_bytes]
            # PCM16 int16 → float32 in [-1, 1]. Wrap as (1, samples) torch tensor.
            audio = torch.from_numpy(np.frombuffer(frame_int16, dtype=np.int16).astype(np.float32) / 32768.0).unsqueeze(
                0
            )
            probs.append(self._model(audio, self._sample_rate).item())
        # Count trailing probs below threshold.
        silence_chunks = 0
        for prob in reversed(probs):
            if prob >= self._threshold:
                break
            silence_chunks += 1
        return silence_chunks * self.chunk_ms

    def reset(self) -> None:
        """Drop the model's internal LSTM state. No-op on the first call."""
        self._model.reset_states()


# Runtime-checkable Protocol conformance: SileroVad has the same two methods
# (`trailing_silence_ms`, `reset`) as the Protocol, so isinstance checks pass.
# The Protocol is defined in batch_stt.py; we don't re-declare it here to
# avoid a circular import.
_ = VadEngine  # silence linter; the Protocol is satisfied structurally
