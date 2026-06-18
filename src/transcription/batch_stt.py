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

import base64
from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from src.schemas.audio import AudioChunk
from src.schemas.transcript import TranscriptSegment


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


class WebRtcVad:
    """Trailing-silence detector backed by the `webrtcvad` C library.

    Reports how many milliseconds of trailing silence a PCM16 mono buffer
    contains, so the orchestrator can decide when to slice on a natural
    pause (Trigger A in the hybrid chunking algorithm).

    Args:
        aggressiveness: 0-3; higher = more aggressive (more frames
            classified as non-speech). Default 2 matches the Google
            WebRTC demo.
        frame_duration_ms: must be 10, 20, or 30 (webrtcvad constraint).
        sample_rate: must be 8000, 16000, 32000, or 48000 Hz.
            Default 16000 (matches the rest of the pipeline).
    """

    _SUPPORTED_FRAME_MS = (10, 20, 30)
    _SUPPORTED_SAMPLE_RATES = (8000, 16000, 32000, 48000)

    def __init__(
        self,
        aggressiveness: int = 2,
        *,
        frame_duration_ms: int = 30,
        sample_rate: int = 16000,
    ) -> None:
        if frame_duration_ms not in self._SUPPORTED_FRAME_MS:
            raise ValueError(f"frame_duration_ms must be one of {self._SUPPORTED_FRAME_MS}, got {frame_duration_ms}")
        if sample_rate not in self._SUPPORTED_SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {self._SUPPORTED_SAMPLE_RATES}, got {sample_rate}")
        if not 0 <= aggressiveness <= 3:
            raise ValueError(f"aggressiveness must be 0-3, got {aggressiveness}")
        # Lazy import — only required when this class is actually used.
        import webrtcvad  # type: ignore[import-untyped]

        self._vad = webrtcvad.Vad(aggressiveness)
        self._frame_duration_ms = frame_duration_ms
        self._sample_rate = sample_rate
        self._frame_bytes = sample_rate * 2 * frame_duration_ms // 1000

    def trailing_silence_ms(self, pcm: bytes) -> int:
        """Return the duration (ms) of silence at the END of `pcm`.

        Walks the buffer in `frame_duration_ms` frames from the back,
        stopping at the first frame classified as speech. If the buffer
        is all-silence, returns the buffer's full duration. If the
        buffer is all-speech, returns 0.

        Buffers whose byte length is not a multiple of the frame size
        are truncated to a whole-frame boundary before processing.
        """
        if not pcm:
            return 0
        # Process whole frames only
        usable = (len(pcm) // self._frame_bytes) * self._frame_bytes
        if usable == 0:
            return 0
        # Walk from the back
        silence_frames = 0
        for start in range(usable - self._frame_bytes, -1, -self._frame_bytes):
            frame = pcm[start : start + self._frame_bytes]
            if self._vad.is_speech(frame, self._sample_rate):
                break
            silence_frames += 1
        return silence_frames * self._frame_duration_ms

    def reset(self) -> None:
        """No-op kept for API symmetry with future VAD engines."""
        # webrtcvad is stateless across calls; nothing to reset.
        return


__all__ = ["PcmBuffer", "WebRtcVad"]


@runtime_checkable
class VadEngine(Protocol):
    """Pluggable voice-activity detector. Reports trailing-silence duration in
    a PCM16 mono 16 kHz buffer. Implementations are pure (no I/O).

    The orchestrator owns a `VadEngine` instance and queries it once per
    chunk. Implementations may be stateful (e.g. WebRTC's rolling state),
    but the contract is `trailing_silence_ms(pcm) -> int` — the trailing
    silence in the supplied buffer, in milliseconds.
    """

    def trailing_silence_ms(self, pcm: bytes) -> int:
        """Return ms of silence at the END of `pcm`. 0 = all speech."""
        ...

    def reset(self) -> None:
        """Drop any internal per-call state. No-op for stateless impls."""
        ...


class NoopVad:
    """VAD that always reports 0 ms silence — Trigger A never fires; only
    Trigger B (time-based force-cut) drives segmentation. Useful as a
    baseline for A/B benchmarks and for tests that don't care about VAD."""

    def trailing_silence_ms(self, pcm: bytes) -> int:
        return 0

    def reset(self) -> None:
        return


class TextStitcher:
    """Word-level overlap dedup for the Trigger B path.

    The orchestrator's Trigger B sends overlapping audio to the batch STT
    engine (the last `overlap_ms` is retained between slices). The engine
    returns text that overlaps with the previous partial. This class
    finds the longest word-level suffix of `previous` that is a prefix
    of `current` and concatenates: `previous + " " + current[overlap_words:]`.

    Tokenization is `text.split()` so punctuation stays attached to its
    word. This is intentional — Whisper outputs punctuation attached,
    and matching on word boundaries is more stable than on characters
    (where the engine may add or drop spaces or apostrophes).

    Edge cases:
      * `previous == ""`                → return `current`
      * `current == ""`                 → return `previous`
      * overlap == 0 words              → return `previous + " " + current`
      * overlap >= len(current) words   → return `previous` (current is a strict subset)
      * overlap >= len(previous) words  → return `current` (previous is a strict subset)
    """

    @staticmethod
    def merge(previous: str, current: str) -> str:
        prev_words = previous.split()
        curr_words = current.split()
        # Find the longest k such that prev_words[-k:] == curr_words[:k].
        # Start from the largest possible k and shrink.
        max_k = min(len(prev_words), len(curr_words))
        for k in range(max_k, 0, -1):
            if prev_words[-k:] == curr_words[:k]:
                if k == len(curr_words):
                    return previous  # current is a strict subset
                return previous + " " + " ".join(curr_words[k:])
        # No prefix overlap — check if all of `previous` appears as a
        # contiguous substring of `current` (previous is a strict subset).
        if len(prev_words) > 1 and len(curr_words) >= len(prev_words):
            prev_tuple = tuple(prev_words)
            for i in range(len(curr_words) - len(prev_words) + 1):
                if tuple(curr_words[i : i + len(prev_words)]) == prev_tuple:
                    return current
        # No overlap
        if not prev_words:
            return current
        if not curr_words:
            return previous
        return previous + " " + current


__all__ = ["MockEngine", "NoopEngine", "NoopVad", "PcmBuffer", "TextStitcher", "VadEngine", "WebRtcVad"]


class NoopEngine:
    """STT engine that always returns "". The zero-cost baseline.

    Useful for:
      * Pipeline smoke tests that don't care about STT output
      * A/B benchmarks that want to measure non-STT costs in isolation
      * CI runs that should not incur LLM/Stt cost

    The orchestrator treats an empty response identically to "no
    transcription yet" — it does NOT emit a segment with empty text.
    See Task 12 for the empty-text handling.
    """

    async def transcribe_pcm(
        self,
        session_id: str,
        speaker: str,
        pcm: bytes,
        sample_rate: int,
    ) -> str:
        return ""


class MockEngine:
    """STT engine that returns scripted text in rotation per call.

    Useful for:
      * Deterministic end-to-end demos where you want specific
        transcriptions to appear at specific points
      * Integration tests that assert on segment text content

    Each call to `transcribe_pcm` returns the next script in the
    round-robin. Once the list is exhausted, the engine returns ""
    so the caller can detect the end of scripted content (and the
    orchestrator will not emit empty segments).
    """

    def __init__(self, scripts: list[str] | None = None) -> None:
        self._scripts = list(scripts) if scripts else []
        self._index = 0

    async def transcribe_pcm(
        self,
        session_id: str,
        speaker: str,
        pcm: bytes,
        sample_rate: int,
    ) -> str:
        if self._index >= len(self._scripts):
            return ""
        text = self._scripts[self._index]
        self._index += 1
        return text


@runtime_checkable
class BatchSttEngine(Protocol):
    """Pluggable batch STT backend. Accepts a PCM blob, returns text.

    Implementations may be local stubs (`NoopEngine`, `MockEngine`),
    a vendor SDK (`OpenAIWhisperEngine`), or a multi-modal LLM
    (`GeminiBatchEngine`). The orchestrator only depends on this
    surface — never on a specific engine class.
    """

    async def transcribe_pcm(
        self,
        session_id: str,
        speaker: str,
        pcm: bytes,
        sample_rate: int,
    ) -> str:
        """Return the transcribed text for the PCM buffer."""
        ...


class BatchSttOrchestrator:
    """Hybrid chunking state machine — composes a VAD and a batch STT engine.

    Algorithm (per session):

    1. Decode the chunk: `pcm = base64.b64decode(chunk.audio_b64)`.
    2. Advance `clock_ms` by `len(pcm) / 2 / sample_rate * 1000`.
    3. `buffer.append(pcm)`. Record `current_speaker = chunk.speaker`.
    4. `silence = vad.trailing_silence_ms(buffer.snapshot())`.
    5. Trigger A — `silence >= silence_ms` and `buffer.duration_ms() > 0`:
       * `audio = buffer.snapshot()`
       * `start_ms = clock_ms - buffer.duration_ms()`; `end_ms = clock_ms`
       * `buffer.clear()`; `previous_partial_text = ""`
       * Yield `kind="final"`, `text=await engine.transcribe_pcm(...)`,
         `speaker=current_speaker`
    6. Trigger B — `buffer.duration_ms() >= max_buffer_ms` (TODO Task 8):
       time-based forced overlap with stitching.

    Errors from `engine.transcribe_pcm` are caught at this layer
    (TODO Task 16) and emitted as empty segments so the session
    continues.
    """

    def __init__(
        self,
        engine: BatchSttEngine,
        vad: VadEngine,
        *,
        max_buffer_ms: int = 5000,
        overlap_ms: int = 1500,
        silence_ms: int = 500,
        sample_rate: int = 16000,
    ) -> None:
        if overlap_ms >= max_buffer_ms:
            raise ValueError(f"overlap_ms ({overlap_ms}) must be < max_buffer_ms ({max_buffer_ms})")
        self._engine = engine
        self._vad = vad
        self._max_buffer_ms = max_buffer_ms
        self._overlap_ms = overlap_ms
        self._silence_ms = silence_ms
        self._sample_rate = sample_rate
        self._buffer = PcmBuffer(sample_rate=sample_rate)
        self._clock_ms = 0
        self._current_speaker = ""
        self._previous_partial_text = ""

    async def feed(self, session_id: str, chunk: AudioChunk) -> AsyncIterator[TranscriptSegment]:
        """Process one AudioChunk; yield zero or more TranscriptSegments.

        Returns an async generator — callers iterate to drain segments.
        Trigger A may fire; Trigger B may fire (later tasks).
        """
        # Per-chunk: assume PCM16 mono, sample_rate matches self._sample_rate.
        pcm = base64.b64decode(chunk.audio_b64)
        chunk_ms = int(len(pcm) / (self._sample_rate * 2 / 1000))
        self._clock_ms += chunk_ms
        self._buffer.append(pcm)
        self._current_speaker = chunk.speaker

        silence = self._vad.trailing_silence_ms(self._buffer.snapshot())
        if silence >= self._silence_ms and self._buffer.duration_ms() > 0:
            audio = self._buffer.snapshot()
            audio_ms = self._buffer.duration_ms()
            start_ms = self._clock_ms - audio_ms
            end_ms = self._clock_ms
            self._buffer.clear()
            self._previous_partial_text = ""
            self._vad.reset()
            try:
                text = await self._engine.transcribe_pcm(session_id, self._current_speaker, audio, self._sample_rate)
            except Exception:
                text = ""
            yield TranscriptSegment(
                session_id=session_id,
                kind="final",
                speaker=self._current_speaker,
                text=text,
                start_ms=start_ms,
                end_ms=end_ms,
                confidence=1.0,
            )
            return
        # Trigger B: time-based forced overlap → emit 'partial', retain overlap.
        if self._buffer.duration_ms() >= self._max_buffer_ms:
            audio = self._buffer.snapshot()
            audio_ms = self._buffer.duration_ms()
            start_ms = self._clock_ms - audio_ms
            end_ms = self._clock_ms
            try:
                raw = await self._engine.transcribe_pcm(session_id, self._current_speaker, audio, self._sample_rate)
            except Exception:
                raw = ""
            merged = TextStitcher.merge(self._previous_partial_text, raw)
            self._buffer.keep_last_ms(self._overlap_ms)
            self._previous_partial_text = merged
            yield TranscriptSegment(
                session_id=session_id,
                kind="partial",
                speaker=self._current_speaker,
                text=merged,
                start_ms=start_ms,
                end_ms=end_ms,
                confidence=1.0,
            )

    async def flush(self, session_id: str) -> AsyncIterator[TranscriptSegment]:
        """End-of-stream finalizer. Emit one final segment if buffer non-empty.

        Stub for Task 7; Task 11 fills in the implementation.
        """
        # No-op for now
        if False:
            yield None  # pragma: no cover
        return


__all__ = [
    "BatchSttEngine",
    "BatchSttOrchestrator",
    "MockEngine",
    "NoopEngine",
    "NoopVad",
    "PcmBuffer",
    "TextStitcher",
    "VadEngine",
    "WebRtcVad",
]
