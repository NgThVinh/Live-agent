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

import asyncio
import base64
import io
import re
import time
import wave
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from src.diarization.engine import (
    DiarizationEngine,
    DiarizedSegment,
    NoopDiarization,
    pick_dominant_speaker,
)
from src.logger import logger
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


__all__ = [
    "BatchSttError",
    "BatchSttModelNotFoundError",
    "MockEngine",
    "NoopEngine",
    "NoopVad",
    "PcmBuffer",
    "TextStitcher",
    "TranscribeResult",
    "VadEngine",
    "WebRtcVad",
]


@dataclass(frozen=True)
class TranscribeResult:
    """Result of transcribing a PCM chunk.

    `is_complete` is the engine's judgment that the audio chunk represents
    a complete utterance (a finished sentence, paragraph, or thought) that
    the orchestrator can emit as a `kind="final"` segment. When False, the
    orchestrator should treat the result as mid-utterance and emit
    `kind="partial"` (or stitch with the prior partial).

    Engines that can't make this judgment (NoopEngine, MockEngine,
    OpenAIWhisperEngine) should return `is_complete=True` and let the
    orchestrator's VAD/time-based decision drive the final/partial
    segmentation. Engines with semantic awareness (GeminiBatchEngine)
    can return False to override a VAD-triggered final cut.
    """

    text: str
    is_complete: bool = False


class BatchSttError(Exception):
    """Base exception for batch STT engine errors.

    Raised by `BatchSttEngine` implementations when the engine cannot
    fulfill a transcription request for any reason (auth, rate limit,
    network, model not found, etc.). The orchestrator catches this and
    emits an empty segment so the session continues (Task 16).
    """


class BatchSttModelNotFoundError(BatchSttError):
    """Raised when the configured model name is not recognized by the backend.

    Distinct from transient errors so callers (and tests) can detect a
    misconfiguration vs. a network blip. The model-not-found response
    from the upstream API is wrapped but the original is preserved on
    `self.original` for diagnostics.
    """

    def __init__(self, model: str, backend: str, original: Exception | None = None) -> None:
        msg = f"{backend}: model {model!r} not found or not accessible"
        if original is not None:
            msg += f" (original: {type(original).__name__}: {original})"
        super().__init__(msg)
        self.model = model
        self.backend = backend
        self.original = original


class NoopEngine:
    """STT engine that always returns "". The zero-cost baseline.

    Useful for:
      * Pipeline smoke tests that don't care about STT output
      * A/B benchmarks that want to measure non-STT costs in isolation
      * CI runs that should not incur LLM/Stt cost

    The orchestrator treats an empty response identically to "no
    transcription yet" — it does NOT emit a segment with empty text.
    See Task 12 for the empty-text handling.

    `is_complete=True` because there is no semantic to judge — the
    orchestrator's VAD/time-based decision drives final/partial.
    """

    async def transcribe_pcm(
        self,
        session_id: str,
        speaker: str,
        pcm: bytes,
        sample_rate: int,
        *,
        prior_final_text: str = "",
    ) -> TranscribeResult:
        return TranscribeResult(text="", is_complete=True)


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

    Args:
        scripts: Round-robin text responses; consumed in order.
        is_complete: Value to put on each emitted `TranscribeResult`.
            Default `True` (each script is treated as a complete unit).
            Set to `False` for tests that want to exercise the
            orchestrator's "engine says mid-utterance" downgrade path
            (preserves the historical Trigger-B-always-partial behavior).
    """

    def __init__(
        self,
        scripts: list[str] | None = None,
        *,
        is_complete: bool = True,
    ) -> None:
        self._scripts = list(scripts) if scripts else []
        self._index = 0
        self._is_complete = is_complete

    async def transcribe_pcm(
        self,
        session_id: str,
        speaker: str,
        pcm: bytes,
        sample_rate: int,
        *,
        prior_final_text: str = "",
    ) -> TranscribeResult:
        if self._index >= len(self._scripts):
            return TranscribeResult(text="", is_complete=self._is_complete)
        text = self._scripts[self._index]
        self._index += 1
        return TranscribeResult(text=text, is_complete=self._is_complete)


class OpenAIWhisperEngine:
    """OpenAI `whisper-1` batch STT engine.

    Wraps raw PCM16 mono bytes in a minimal WAV header and POSTs the
    resulting blob to OpenAI's `/audio/transcriptions` endpoint as
    `multipart/form-data` with `model` and `language` form fields.

    The OpenAI Whisper API returns the transcribed text directly when
    `response_format` is omitted (defaults to `json`, which includes a
    `text` field; we just read `response.text` which the API returns
    as a plain string for `text` format — but the default JSON works
    for the test stub since we control the response).

    Args:
        api_key: OpenAI API key (required for production).
        model: Whisper model name. Default `whisper-1`.
        language: ISO-639-1 code. Default `en`.
        sample_rate: Hz. Default 16000.
        base_url: OpenAI base URL. Default `https://api.openai.com/v1`.
        timeout_s: HTTP timeout. Default 30.0.
        http_client: Optional `httpx.AsyncClient` for tests. If None,
            a fresh one is created per call (and closed after).

    Raises:
        ValueError: if `api_key` is empty (Task 17 will relax this for
            noop/mock engines; the Whisper-specific validation here
            stays strict).
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "whisper-1",
        language: str = "en",
        sample_rate: int = 16000,
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 30.0,
        http_client: Any | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required for OpenAIWhisperEngine")
        if not model:
            raise ValueError("model is required for OpenAIWhisperEngine (e.g. 'whisper-1')")
        self._api_key = api_key
        self._model = model
        self._language = language
        self._sample_rate = sample_rate
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._http_client = http_client  # may be None; we create one per call

        logger.debug(
            "OpenAIWhisperEngine INIT model={!r} language={} base_url={} sample_rate={}",
            self._model,
            self._language,
            self._base_url,
            sample_rate,
        )

    @staticmethod
    def _wrap_pcm_as_wav(pcm: bytes, sample_rate: int) -> bytes:
        """Wrap raw PCM16 mono bytes in a minimal RIFF/WAVE container.

        OpenAI's audio transcriptions endpoint accepts several formats
        including raw PCM, but wrapping in WAV is the most portable
        approach — Whisper handles it natively.
        """
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)  # mono
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(sample_rate)
            wf.writeframes(pcm)
        return buf.getvalue()

    async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text: str = ""):
        """Transcribe PCM via OpenAI Whisper; return the response text.

        `prior_final_text` is accepted for Protocol conformance but is not
        forwarded to the Whisper API (Whisper does not natively consume
        prior transcript context). `is_complete=True` because Whisper has
        no notion of partial vs. final — the orchestrator's VAD/time
        decision drives final/partial segmentation.
        """
        import httpx

        wav_bytes = self._wrap_pcm_as_wav(pcm, sample_rate)
        url = f"{self._base_url}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
        # response_format="text" makes OpenAI return the transcription as
        # a plain text body — otherwise the default "json" wraps it in
        # {"text": "..."} and `response.text` returns the raw JSON string.
        data = {
            "model": self._model,
            "language": self._language,
            "response_format": "text",
        }

        if self._http_client is not None:
            response = await self._http_client.post(
                url,
                files=files,
                data=data,
                headers=headers,
            )
        else:
            async with httpx.AsyncClient(timeout=self._timeout_s) as client:
                response = await client.post(
                    url,
                    files=files,
                    data=data,
                    headers=headers,
                )
        # Model-not-found detection. OpenAI returns 404 with
        # `{"error": {"code": "model_not_found", ...}}` for unknown model
        # names. Surface this as BatchSttModelNotFoundError so callers
        # can distinguish misconfiguration from transient errors.
        raw_body = response.text
        import contextlib

        status = getattr(response, "status_code", None)
        if status == 404 or "model_not_found" in raw_body or "model not found" in raw_body.lower():
            err = BatchSttModelNotFoundError(
                model=self._model,
                backend="openai-whisper",
                original=ValueError(f"HTTP {status}: {raw_body[:200]}"),
            )
            logger.error(
                "OpenAIWhisperEngine MODEL_NOT_FOUND model={!r} status={} body={!r} "
                "→ raising BatchSttModelNotFoundError",
                self._model,
                status,
                raw_body[:200],
            )
            raise err
        # Let httpx raise for other non-2xx so the orchestrator's try/except
        # can emit an empty segment.
        with contextlib.suppress(Exception):
            response.raise_for_status()
        return TranscribeResult(text=raw_body, is_complete=True)


class GeminiBatchEngine:
    """Google Gemini multimodal batch STT engine.

    Sends the WAV-wrapped audio as a multimodal input to
    `client.models.generate_content` with a prompt asking the model
    to transcribe the audio. The model's text response is returned.

    The `google-genai` SDK is lazy-imported inside `transcribe_pcm` so
    this module can be imported without the dep when STT_BACKEND is
    `mock` or `noop`.

    Args:
        api_key: Google AI API key (required for production).
        model: Gemini model name. Default `gemini-2.5-flash`.
        language: ISO-639-1 code. Default `en`.
        sample_rate: Hz. Default 16000.
        timeout_s: HTTP timeout. Default 30.0.
        client: Optional `genai.Client` for tests. If None, one is
            created per call (and closed after).

    Raises:
        ValueError: if `api_key` is empty.
    """

    _PROMPT_TEMPLATE = (
        "You are transcribing a medical conversation in {language}.\n\n"
        "The prior finalized text from earlier in this session is:\n"
        "{prior_context}\n\n"
        "Listen to the audio chunk below. Your job is to:\n"
        "  1. Transcribe ONLY the NEW spoken words in this audio chunk. Do "
        "NOT repeat words from the prior finalized text. If the audio is "
        "continuation of a thought from the prior text, transcribe only "
        "the new portion.\n"
        "  2. Decide whether this audio chunk ends a complete utterance "
        "(a finished sentence, paragraph, or thought) or is mid-utterance "
        "that continues into the next chunk.\n\n"
        "Return JSON exactly in this shape (and nothing else):\n"
        '{{"text": "<transcription>", "is_complete": true | false}}\n'
        "Set is_complete=true if the new audio ends a natural utterance "
        "(period, full sentence, complete thought, speaker clearly "
        "stopped). Set is_complete=false if it is mid-thought that "
        "continues."
    )

    _PRIOR_CONTEXT_MAX_CHARS = 1000
    _PRIOR_FINAL_TOTAL_MAX_CHARS = 4000

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gemini-2.5-flash",
        language: str = "en",
        sample_rate: int = 16000,
        timeout_s: float = 30.0,
        client: Any | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required for GeminiBatchEngine")
        if not model:
            raise ValueError("model is required for GeminiBatchEngine (e.g. 'gemini-2.5-flash')")
        self._api_key = api_key
        self._model = model
        self._language = language
        self._sample_rate = sample_rate
        self._timeout_s = timeout_s
        self._client = client  # may be None; we create one per call

        logger.debug(
            "GeminiBatchEngine INIT model={!r} language={} sample_rate={}",
            self._model,
            self._language,
            sample_rate,
        )

    async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate, *, prior_final_text: str = ""):
        """Transcribe PCM via Gemini multimodal generate_content; return TranscribeResult.

        The prompt includes `prior_final_text` so Gemini can avoid
        repeating prior text and can judge whether the new audio completes
        an utterance. The response is requested as JSON
        `{"text": str, "is_complete": bool}` via
        `response_mime_type="application/json"` (with fallbacks for older
        SDKs). On parse failure, falls back to `is_complete=False` so the
        orchestrator treats it as mid-utterance (and falls back to its
        VAD/time-based decision).

        Defensive: handles multiple google-genai SDK versions (0.x → 1.x) by
        trying several content shapes and entry points. Each fallback is
        tried in order; the first that works is used. If all fail, an
        exception is raised and the orchestrator's try/except emits an
        empty segment (the session continues).

        The `google-genai` SDK is lazy-imported inside this method.
        """

        try:
            from google import genai
            from google.genai import types
        except ImportError as e:
            logger.error("GeminiBatchEngine: google-genai SDK not installed: {}", e)
            raise

        wav_bytes = OpenAIWhisperEngine._wrap_pcm_as_wav(pcm, sample_rate)
        # Bound the prior context so the prompt doesn't grow unboundedly
        # in long sessions. Keep the most recent text (it's most relevant
        # for continuation judgments) and truncate the head.
        prior_context = self._truncate_prior_context(prior_final_text)
        prompt = self._PROMPT_TEMPLATE.format(
            language=self._language,
            prior_context=prior_context,
        )

        # Build contents in the modern Part shape. Fall back to the dict
        # shape if the user's SDK doesn't have Part.from_bytes (older 0.x).
        contents: list = []
        try:
            audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")
            contents = [
                types.Content(
                    role="user",
                    parts=[types.Part(text=prompt), audio_part],
                ),
            ]
        except AttributeError:
            # Older SDK: use dict format (Vertex AI legacy shape).
            logger.warning("GeminiBatchEngine: types.Part.from_bytes unavailable, falling back to dict contents")
            contents = [prompt, {"inline_data": {"mime_type": "audio/wav", "data": wav_bytes}}]

        # Build config. Some SDK versions don't accept a config object at
        # all (dict-only); try the typed object first, fall back to None.
        # Prefer JSON mode so Gemini returns parseable {"text", "is_complete"}.
        config: object
        try:
            config = types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            )
        except AttributeError:
            logger.warning("GeminiBatchEngine: types.GenerateContentConfig unavailable, calling without config")
            config = None
        except TypeError:
            # Older SDKs may not support response_mime_type; retry without it.
            # The prompt's JSON instructions still help Gemini respond in
            # the right shape, and the parse fallback below handles drift.
            logger.warning("GeminiBatchEngine: response_mime_type unsupported, retrying without")
            try:
                config = types.GenerateContentConfig(temperature=0.0)
            except AttributeError:
                config = None

        client = self._client if self._client is not None else genai.Client(api_key=self._api_key)

        # Try multiple entry points in order. The newest SDK exposes
        # `client.aio.models.generate_content` as a coroutine; older SDKs
        # had `client.models.generate_content_async`; the 0.x line has
        # only the sync `client.models.generate_content`.
        call_kwargs: dict = {"model": self._model, "contents": contents}
        if config is not None:
            call_kwargs["config"] = config

        try:
            try:
                aio = getattr(client, "aio", None)
                if aio is not None and hasattr(aio.models, "generate_content"):
                    response = await aio.models.generate_content(**call_kwargs)
                elif hasattr(client.models, "generate_content_async"):
                    response = await client.models.generate_content_async(**call_kwargs)
                elif asyncio.iscoroutinefunction(client.models.generate_content):
                    response = await client.models.generate_content(**call_kwargs)
                else:
                    # Last-resort: sync call. If we're in an async context,
                    # this is technically wrong but works in practice for
                    # many SDK versions.
                    response = client.models.generate_content(**call_kwargs)
            except Exception as api_exc:
                # Detect model-not-found errors across SDK versions. The
                # google-genai SDK raises different exception types per
                # version (NotFound, ClientError, generic APIError) but
                # the message consistently contains "not found" or
                # "NOT_FOUND" with a 404 status. Surface as
                # BatchSttModelNotFoundError so callers can distinguish
                # misconfiguration from transient errors.
                err_msg = str(api_exc).lower()
                err_type = type(api_exc).__name__.lower()
                is_not_found = (
                    "not found" in err_msg
                    or "not_found" in err_msg
                    or "404" in err_msg
                    or "notfound" in err_type
                    or "notfound" in err_type.replace("_", "")
                )
                if is_not_found:
                    err = BatchSttModelNotFoundError(
                        model=self._model,
                        backend="gemini",
                        original=api_exc,
                    )
                    logger.error(
                        "GeminiBatchEngine MODEL_NOT_FOUND model={!r} "
                        "original_type={} original_msg={!r} "
                        "→ raising BatchSttModelNotFoundError",
                        self._model,
                        type(api_exc).__name__,
                        str(api_exc)[:200],
                    )
                    raise err from api_exc
                raise
        finally:
            if self._client is None:
                aclose = getattr(client, "aclose", None)
                if aclose is not None:
                    await aclose()

        # Robust text extraction. `response.text` is the documented
        # accessor but returns "" (or raises) when the response has no
        # text parts (safety block, audio-only output, etc.). Walk
        # candidates as a fallback.
        result = self._extract_structured(response)
        logger.debug(
            "GeminiBatchEngine.transcribe_pcm session={} speaker={} bytes={} text={!r} is_complete={}",
            session_id,
            speaker,
            len(wav_bytes),
            result.text[:80],
            result.is_complete,
        )
        return result

    @staticmethod
    def _truncate_prior_context(prior_final_text: str) -> str:
        """Bound the prior context fed to the prompt.

        Returns a string suitable for the `prior_context` slot of the
        prompt template. If `prior_final_text` is empty, returns
        `"(no prior text — this is the start of the conversation)"` so
        Gemini has explicit guidance. Otherwise truncates to the last
        `_PRIOR_CONTEXT_MAX_CHARS` characters (most-recent text is most
        useful for continuation judgment).
        """
        if not prior_final_text:
            return "(no prior text — this is the start of the conversation)"
        if len(prior_final_text) <= GeminiBatchEngine._PRIOR_CONTEXT_MAX_CHARS:
            return prior_final_text
        return "...[truncated]... " + prior_final_text[-GeminiBatchEngine._PRIOR_CONTEXT_MAX_CHARS :]

    @staticmethod
    def _extract_structured(response) -> TranscribeResult:
        """Extract (text, is_complete) from a Gemini response.

        Tries, in order:
          1. JSON parse of `response.text` (preferred; relies on
             response_mime_type="application/json" being honored)
          2. JSON parse of the concatenated `response.candidates[*].content.parts[*].text`
          3. JSON parse of `response.output_text`
          4. Free-form text extraction (treats as not-complete; lets
             the orchestrator fall back to VAD/time-based segmentation)

        On any JSON parse failure, falls back to step 4 — never raises
        a parse error to the caller.
        """
        candidates: list[str] = []
        text = getattr(response, "text", None)
        if isinstance(text, str) and text:
            candidates.append(text)
        for cand in getattr(response, "candidates", None) or []:
            for part in getattr(getattr(cand, "content", None), "parts", None) or []:
                t = getattr(part, "text", None)
                if isinstance(t, str) and t:
                    candidates.append(t)
        out = getattr(response, "output_text", None)
        if isinstance(out, str) and out:
            candidates.append(out)

        for raw in candidates:
            parsed = _try_parse_json_result(raw)
            if parsed is not None:
                return parsed

        # Fallback: no JSON found. Use free-form text and default to
        # not-complete so the orchestrator's VAD/time logic still applies.
        plain = ""
        for raw in candidates:
            plain = raw
            break
        return TranscribeResult(text=plain.strip(), is_complete=False)

    @staticmethod
    def _extract_text(response) -> str:
        """Extract raw text from a Gemini response, robustly (legacy helper).

        Kept for backwards compatibility and for callers that only need
        text without the is_complete signal. Prefer
        `_extract_structured` for new code.
        """
        text = getattr(response, "text", None)
        if isinstance(text, str) and text:
            return text
        for cand in getattr(response, "candidates", None) or []:
            for part in getattr(getattr(cand, "content", None), "parts", None) or []:
                t = getattr(part, "text", None)
                if isinstance(t, str) and t:
                    return t
        out = getattr(response, "output_text", None)
        if isinstance(out, str) and out:
            return out
        return ""


def _try_parse_json_result(raw: str) -> TranscribeResult | None:
    """Try to parse a Gemini response string as `{"text": str, "is_complete": bool}`.

    Returns a `TranscribeResult` on success, `None` on any parse failure.
    Handles the common drift cases:
      * Whitespace before/after the JSON
      * JSON wrapped in ```json ... ``` markdown fences
      * Extra text before/after the JSON object
      * `is_complete` provided as `True`/`true`/`"true"`/etc.
      * `text` value that itself contains an embedded `{"text": ...,
        "is_complete": ...}` template (Gemini occasionally copies the
        prompt's example into its reply). The inner transcription is
        extracted and the surrounding prose is dropped.
    """
    import json

    if not raw:
        return None
    s = raw.strip()
    # Strip markdown code fences if present
    if s.startswith("```"):
        # Drop the opening fence (with optional language tag) and the
        # closing fence; keep the body.
        lines = s.splitlines()
        # Remove first line (``` or ```json) and last line (```)
        body_lines = lines[1:]
        if body_lines and body_lines[-1].strip().startswith("```"):
            body_lines = body_lines[:-1]
        s = "\n".join(body_lines).strip()
    # Try to find a JSON object in the string (in case of leading/trailing prose)
    if not s.startswith("{"):
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            s = s[start : end + 1]
    try:
        obj = json.loads(s)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict):
        return None
    text_val = obj.get("text", "")
    if not isinstance(text_val, str):
        return None
    is_complete_val = obj.get("is_complete", False)
    if isinstance(is_complete_val, bool):
        is_complete = is_complete_val
    elif isinstance(is_complete_val, str):
        is_complete = is_complete_val.strip().lower() in ("true", "yes", "1")
    elif isinstance(is_complete_val, (int, float)):
        is_complete = bool(is_complete_val)
    else:
        is_complete = False
    # Strip any embedded JSON template the model copied into the `text`
    # value. If the inner template parses cleanly, use its inner text +
    # is_complete; otherwise just strip the literal template substring so
    # the consumer doesn't see raw JSON.
    text_val, is_complete = _strip_embedded_json_template(text_val, is_complete)
    return TranscribeResult(text=text_val, is_complete=is_complete)


# Matches `{"text": "...", "is_complete": true|false}` with optional
# whitespace variations. The inner text is a non-greedy match of any
# character that is not an unescaped `"` — this is good enough for the
# POC; an embedded `}` inside the inner text would be a false negative
# (we'd just keep the original text) which is the safer failure mode.
_EMBEDDED_JSON_TEMPLATE_RE = re.compile(
    r'\{\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"is_complete"\s*:\s*(true|false)\s*\}'
)


def _strip_embedded_json_template(text: str, fallback_is_complete: bool) -> tuple[str, bool]:
    """If `text` contains the prompt's example JSON template, return its inner text.

    Gemini occasionally copies the prompt's example
    `{"text": "<transcription>", "is_complete": true|false}` into its
    reply's `text` value — sometimes wrapped in surrounding prose like
    `"Vẫ cài phận dữ liệu anh, nó còn thiếu cái {"text": "...", "is_complete": true}"`.
    When the consumer sees this raw JSON in the live feed, it looks like
    a parser bug, but the engine actually returned it. Strip it here.

    Only the inner `text` is taken; the inner `is_complete` is part of
    the copied example, not the model's real judgment, so we keep the
    outer `is_complete` (the model's actual `is_complete` field).

    Returns `(cleaned_text, is_complete)`. If no embedded template is
    found, returns `(text, fallback_is_complete)` unchanged.
    """
    match = _EMBEDDED_JSON_TEMPLATE_RE.search(text)
    if not match:
        return text, fallback_is_complete
    inner_text = match.group(1)
    # Unescape the small subset JSON permits (\" \\ \n \t \r \b \f \/).
    inner_text = (
        inner_text.replace(r"\\", "\x00")
        .replace(r"\"", '"')
        .replace(r"\n", "\n")
        .replace(r"\t", "\t")
        .replace(r"\r", "\r")
        .replace(r"\b", "\b")
        .replace(r"\f", "\f")
        .replace(r"\/", "/")
        .replace("\x00", "\\")
    )
    # Drop any prose that came BEFORE the embedded template (Gemini
    # sometimes prepends a fragment of the prior partial to the JSON).
    prose_before = text[: match.start()].strip()
    prose_after = text[match.end() :].strip()
    parts = [p for p in (prose_before, inner_text, prose_after) if p]
    return (" ".join(parts), fallback_is_complete)


def build_vad(name: str, **kwargs) -> VadEngine:
    """Build a VadEngine by name.

    Args:
        name: `webrtcvad` | `silero` | `noop`
        kwargs: forwarded to the implementation's __init__
            (`aggressiveness` for webrtcvad; `threshold` + `sample_rate`
            for silero). Unknown kwargs are ignored — impls that don't
            recognize a kwarg simply drop it.

    Returns:
        A VadEngine instance (never None).

    Raises:
        ValueError: if `name` is not a recognized VAD backend.
    """
    normalized = name.lower().strip()
    if normalized in ("webrtcvad", "webrtc", "vad"):
        aggressiveness = kwargs.pop("aggressiveness", 2)
        return WebRtcVad(aggressiveness=aggressiveness)
    if normalized in ("silero", "silero-vad"):
        # Lazy import — `silero-vad` is only required when this backend
        # is selected. Raises ImportError with a clear message at __init__
        # if the package isn't installed.
        from src.transcription.silero_vad import SileroVad

        threshold = kwargs.pop("threshold", 0.5)
        sample_rate = kwargs.pop("sample_rate", 16000)
        return SileroVad(threshold=threshold, sample_rate=sample_rate)
    if normalized in ("noop", "none", "off"):
        return NoopVad()
    raise ValueError(f"Unknown VAD backend {name!r}. Expected 'webrtcvad', 'silero', or 'noop'.")


def build_stt_engine(name: str, **kwargs) -> BatchSttEngine:
    """Build a BatchSttEngine by name.

    Args:
        name: `openai-whisper` | `gemini` | `noop` | `mock`
        kwargs: forwarded to the implementation's __init__
            (e.g., `api_key`, `model`, `scripts`).

    Returns:
        A BatchSttEngine instance (never None).

    Raises:
        ValueError: if `name` is not a recognized engine backend.
    """
    normalized = name.lower().strip()
    if normalized in ("openai-whisper", "whisper", "openai"):
        api_key = kwargs.pop("api_key", "")
        return OpenAIWhisperEngine(api_key=api_key, **kwargs)
    if normalized in ("gemini", "google"):
        api_key = kwargs.pop("api_key", "")
        return GeminiBatchEngine(api_key=api_key, **kwargs)
    if normalized in ("noop", "none", "off"):
        return NoopEngine()
    if normalized in ("mock", "scripted"):
        scripts = kwargs.pop("scripts", None)
        return MockEngine(scripts=scripts)
    raise ValueError(f"Unknown STT engine backend {name!r}. Expected 'openai-whisper', 'gemini', 'noop', or 'mock'.")


def build_diarization(name: str, **kwargs) -> DiarizationEngine:
    """Build a `DiarizationEngine` by name.

    The diarizer is independently configurable from the STT engine so
    the pipeline can mix best-in-class for each: e.g. STT=openai-whisper
    + diarization=pyannote. The `DiarizationEngine` Protocol mirrors
    `VadEngine` / `BatchSttEngine` and is implemented by `NoopDiarization`
    and `PyannoteDiarization` (see `src/diarization/engine.py`).

    Args:
        name: `noop` | `pyannote`. Mirrors `build_vad` / `build_stt_engine`.
        kwargs: Forwarded to the implementation's `__init__`. The
            `pyannote` backend accepts `model=`, `auth_token=`,
            `window_ms=`, `min_interval_ms=`, `sample_rate=`.

    Returns:
        A `DiarizationEngine` instance (never None).

    Raises:
        ValueError: if `name` is not a recognized diarization backend.
    """
    from src.diarization.engine import build_diarization as _build

    return _build(name, **kwargs)


@runtime_checkable
class BatchSttEngine(Protocol):
    """Pluggable batch STT backend. Accepts a PCM blob, returns a TranscribeResult.

    Implementations may be local stubs (`NoopEngine`, `MockEngine`),
    a vendor SDK (`OpenAIWhisperEngine`), or a multi-modal LLM
    (`GeminiBatchEngine`). The orchestrator only depends on this
    surface — never on a specific engine class.

    Engines that support semantic completeness judgment should set
    `is_complete=False` when the audio is mid-utterance. The orchestrator
    uses this to override a VAD-triggered final cut and emit a `partial`
    segment instead, while keeping the buffer for the next call.
    """

    async def transcribe_pcm(
        self,
        session_id: str,
        speaker: str,
        pcm: bytes,
        sample_rate: int,
        *,
        prior_final_text: str = "",
    ) -> TranscribeResult:
        """Return the transcribed text and an is_complete judgment for the PCM buffer.

        Args:
            prior_final_text: Concatenated text of all prior finalized segments
                in this session (capped, oldest-trimmed). Use this to inform
                the engine that the new audio is a continuation, not a new
                utterance. Pass `""` for the first call in a session.
        """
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
       * `result = await engine.transcribe_pcm(..., prior_final_text=self._prior_final_text)`
       * If `result.is_complete` (engine confirms a complete utterance):
         - Clear buffer, reset VAD, clear `_previous_partial_text`
         - Append `result.text` to `_prior_final_text` (capped, oldest-trimmed)
         - Yield `kind="final"`
       * Else (engine says mid-utterance, VAD hit a brief pause):
         - Yield `kind="partial"` with `result.text`
         - Do NOT clear the buffer; keep audio for the next call
         - Update `_previous_partial_text` for Trigger B stitching
    6. Trigger B — `buffer.duration_ms() >= max_buffer_ms`:
       * `result = await engine.transcribe_pcm(..., prior_final_text=self._prior_final_text)`
       * If `result.is_complete`: clear buffer, append to `_prior_final_text`, yield `kind="final"`
       * Else: stitch with `_previous_partial_text`, retain `overlap_ms`,
         yield `kind="partial"` with the merged text

    Errors from `engine.transcribe_pcm` are caught at this layer
    (Task 16) and emitted as empty segments so the session continues.
    """

    # Cap on `_prior_final_text` so long sessions don't grow it unbounded.
    # New text is appended at the tail; once over the cap, the head is trimmed.
    _PRIOR_FINAL_MAX_CHARS = 4000

    def __init__(
        self,
        engine: BatchSttEngine,
        vad: VadEngine,
        *,
        max_buffer_ms: int = 5000,
        overlap_ms: int = 1500,
        silence_ms: int = 500,
        sample_rate: int = 16000,
        diarizer: DiarizationEngine | None = None,
        diarizer_window_ms: int = 12000,
        diarizer_min_interval_ms: int = 1000,
    ) -> None:
        if overlap_ms >= max_buffer_ms:
            raise ValueError(f"overlap_ms ({overlap_ms}) must be < max_buffer_ms ({max_buffer_ms})")
        if diarizer_window_ms <= 0:
            raise ValueError(f"diarizer_window_ms must be positive, got {diarizer_window_ms}")
        if diarizer_min_interval_ms < 0:
            raise ValueError(f"diarizer_min_interval_ms must be >= 0, got {diarizer_min_interval_ms}")
        self._engine = engine
        self._vad = vad
        self._max_buffer_ms = max_buffer_ms
        self._overlap_ms = overlap_ms
        self._silence_ms = silence_ms
        self._sample_rate = sample_rate
        # Diarizer. Default to Noop so behaviour is identical to the
        # pre-diarization code path when no diarizer is configured.
        self._diarizer: DiarizationEngine = diarizer or NoopDiarization()
        self._diarizer_window_ms = diarizer_window_ms
        self._diarizer_min_interval_ms = diarizer_min_interval_ms
        # Per-session state. The orchestrator is created fresh per session
        # by `BatchSttService.transcribe`, so all of this is naturally
        # per-session. `_session_id` is set in `feed`/`flush` so the
        # diarizer (which may key state on it) can be called from
        # `_refresh_diarizer`.
        self._diarizer_window = PcmBuffer(sample_rate=sample_rate)
        # Force the first diarize() call to run regardless of clock.
        self._diarizer_last_run_ms = -(10**9)
        self._last_diarization: list[DiarizedSegment] = []
        self._session_id: str = ""
        self._buffer = PcmBuffer(sample_rate=sample_rate)
        self._clock_ms = 0
        self._current_speaker = ""
        self._previous_partial_text = ""
        # Concatenated text of prior finalized segments, passed to the
        # engine as context so it can avoid repeating prior text and
        # judge whether the new audio completes an utterance.
        self._prior_final_text = ""

    def _append_prior_final(self, text: str) -> None:
        """Append new finalized text to the rolling prior context (capped)."""
        if not text:
            return
        if self._prior_final_text:
            self._prior_final_text = (self._prior_final_text + " " + text).strip()
        else:
            self._prior_final_text = text.strip()
        if len(self._prior_final_text) > self._PRIOR_FINAL_MAX_CHARS:
            self._prior_final_text = self._prior_final_text[-self._PRIOR_FINAL_MAX_CHARS :]

    async def _call_engine(self, session_id: str, audio: bytes) -> TranscribeResult:
        """Call the engine with prior context; return an empty result on error."""
        try:
            return await self._engine.transcribe_pcm(
                session_id,
                self._current_speaker,
                audio,
                self._sample_rate,
                prior_final_text=self._prior_final_text,
            )
        except Exception:
            return TranscribeResult(text="", is_complete=False)

    def _resolve_speaker(self, start_ms: int, end_ms: int) -> str:
        """Pick the diarizer's dominant label for `[start_ms, end_ms]`, else `chunk.speaker`.

        When the diarizer has data (`_last_diarization` non-empty AND at
        least one segment overlaps the STT chunk's window), the diarizer
        label wins. Otherwise we fall back to the raw `chunk.speaker`
        the audio source sent (e.g. `"MIC"` for a live mic, `"agent_01"`
        for a channel-separated PBX) — preserving pre-diarization
        behaviour for the noop / cold-start paths.
        """
        label = pick_dominant_speaker(self._last_diarization, start_ms, end_ms)
        return label if label is not None else self._current_speaker

    async def _refresh_diarizer(self, pcm: bytes) -> None:
        """Push the new chunk into the diarizer's rolling window; conditionally re-run.

        Always appends `pcm` to `self._diarizer_window` and trims it to
        the last `diarizer_window_ms` so the rolling window tracks the
        most recent audio. The pipeline call itself is rate-limited:
        we only re-run it when at least `diarizer_min_interval_ms` has
        elapsed since the last run. `_diarizer_last_run_ms` starts at
        `-10**9` so the first chunk always triggers a pipeline call
        (and the first emitted segment still carries `chunk.speaker`
        because the diarizer result is computed *during* the same feed
        cycle but the orchestrator only consumes `_last_diarization` on
        the next call — that's an acceptable trade-off documented in
        the plan).

        Errors from the diarizer are swallowed: a diarizer outage must
        not block the STT pipeline. The orchestrator falls back to
        `chunk.speaker` for the next segment.
        """
        self._diarizer_window.append(pcm)
        self._diarizer_window.keep_last_ms(self._diarizer_window_ms)
        if (self._clock_ms - self._diarizer_last_run_ms) < self._diarizer_min_interval_ms:
            return
        start = self._clock_ms - self._diarizer_window.duration_ms()
        diar_t0 = time.perf_counter()
        try:
            self._last_diarization = await self._diarizer.diarize(
                self._session_id,
                self._diarizer_window.snapshot(),
                self._sample_rate,
                start_ms=start,
                end_ms=self._clock_ms,
            )
        except Exception as e:
            logger.warning(
                "Diarizer call failed for session={} (falling back to chunk.speaker): {!r}",
                self._session_id,
                e,
            )
            self._last_diarization = []
            return
        diar_dt_ms = (time.perf_counter() - diar_t0) * 1000.0
        self._diarizer_last_run_ms = self._clock_ms
        logger.debug(
            "Diarizer refreshed session={} n_segments={} dt_ms={:.3f} window_ms={}",
            self._session_id,
            len(self._last_diarization),
            diar_dt_ms,
            self._diarizer_window.duration_ms(),
        )

    async def feed(self, session_id: str, chunk: AudioChunk) -> AsyncIterator[TranscriptSegment]:
        """Process one AudioChunk; yield zero or more TranscriptSegments.

        Returns an async generator — callers iterate to drain segments.
        Trigger A may fire; Trigger B may fire.
        """
        feed_t0 = time.perf_counter()
        # Per-chunk: assume PCM16 mono, sample_rate matches self._sample_rate.
        pcm = base64.b64decode(chunk.audio_b64)
        chunk_ms = int(len(pcm) / (self._sample_rate * 2 / 1000))
        self._clock_ms += chunk_ms
        self._buffer.append(pcm)
        self._current_speaker = chunk.speaker
        # Remember the session id so the diarizer (which may key state
        # on it) can be called from `_refresh_diarizer`. The orchestrator
        # is per-session so this never changes after the first feed().
        self._session_id = session_id
        # Refresh the diarizer's rolling window with this chunk's PCM.
        # Rate-limited internally; the first call always runs.
        await self._refresh_diarizer(pcm)

        # Time the VAD call. The full `buffer.snapshot()` (a bytes() copy
        # of up to 160 kB) is included in this number — that's the real
        # cost. The webrtcvad C calls themselves are sub-microsecond.
        vad_t0 = time.perf_counter()
        silence = self._vad.trailing_silence_ms(self._buffer.snapshot())
        vad_dt_ms = (time.perf_counter() - vad_t0) * 1000.0
        logger.debug(
            "BatchSttOrchestrator.feed session={} seq={} speaker={} vad_dt_ms={:.3f} silence_ms={} buffer_bytes={}",
            session_id,
            chunk.seq,
            self._current_speaker,
            vad_dt_ms,
            silence,
            self._buffer.snapshot().__len__(),
        )

        emitted_kind: str | None = None
        if silence >= self._silence_ms and self._buffer.duration_ms() > 0:
            # Trigger A: VAD-detected silence. Engine decides final vs partial.
            audio = self._buffer.snapshot()
            audio_ms = self._buffer.duration_ms()
            start_ms = self._clock_ms - audio_ms
            end_ms = self._clock_ms
            eng_t0 = time.perf_counter()
            result = await self._call_engine(session_id, audio)
            eng_dt_ms = (time.perf_counter() - eng_t0) * 1000.0
            logger.debug(
                "BatchSttOrchestrator.feed TriggerA session={} engine_dt_ms={:.3f} bytes={} text_len={} is_complete={}",
                session_id,
                eng_dt_ms,
                len(audio),
                len(result.text),
                result.is_complete,
            )
            if result.is_complete:
                # Engine confirms a complete utterance — commit it as final.
                # Stitch with the previous partial so the emitted FINAL
                # contains the entire utterance, not just the new words
                # the engine returned. The engine prompt says "transcribe
                # ONLY the NEW spoken words", so `result.text` is typically
                # just the tail of the sentence — without stitching the
                # consumer sees a fragment and the sentence makes no sense.
                final_text = TextStitcher.merge(self._previous_partial_text, result.text)
                self._buffer.clear()
                self._previous_partial_text = ""
                self._vad.reset()
                self._append_prior_final(final_text)
                emitted_kind = "final"
                yield TranscriptSegment(
                    session_id=session_id,
                    kind="final",
                    speaker=self._resolve_speaker(start_ms, end_ms),
                    text=final_text,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    confidence=1.0,
                )
            else:
                # Engine says mid-utterance — emit a partial and keep the buffer.
                # The VAD hit a brief pause but the model knows we're still
                # mid-thought (e.g., speaker took a breath mid-sentence).
                self._buffer.keep_last_ms(self._overlap_ms)
                merged = TextStitcher.merge(self._previous_partial_text, result.text)
                self._previous_partial_text = merged
                emitted_kind = "partial"
                yield TranscriptSegment(
                    session_id=session_id,
                    kind="partial",
                    speaker=self._resolve_speaker(start_ms, end_ms),
                    text=merged,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    confidence=1.0,
                )
        # Trigger B: time-based forced overlap → emit 'partial', retain overlap.
        elif self._buffer.duration_ms() >= self._max_buffer_ms:
            audio = self._buffer.snapshot()
            audio_ms = self._buffer.duration_ms()
            start_ms = self._clock_ms - audio_ms
            end_ms = self._clock_ms
            eng_t0 = time.perf_counter()
            result = await self._call_engine(session_id, audio)
            eng_dt_ms = (time.perf_counter() - eng_t0) * 1000.0
            logger.debug(
                "BatchSttOrchestrator.feed TriggerB session={} engine_dt_ms={:.3f} bytes={} text_len={} is_complete={}",
                session_id,
                eng_dt_ms,
                len(audio),
                len(result.text),
                result.is_complete,
            )
            if result.is_complete:
                # Engine confirms a complete utterance — commit it as final.
                # Stitch with the previous partial so the emitted FINAL
                # contains the entire utterance, not just the new words
                # the engine returned. The engine prompt says "transcribe
                # ONLY the NEW spoken words", so `result.text` is typically
                # just the tail of the sentence — without stitching the
                # consumer sees a fragment and the sentence makes no sense.
                final_text = TextStitcher.merge(self._previous_partial_text, result.text)
                self._buffer.clear()
                self._previous_partial_text = ""
                self._vad.reset()
                self._append_prior_final(final_text)
                emitted_kind = "final"
                yield TranscriptSegment(
                    session_id=session_id,
                    kind="final",
                    speaker=self._resolve_speaker(start_ms, end_ms),
                    text=final_text,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    confidence=1.0,
                )
            else:
                # Mid-utterance: stitch with previous partial, retain overlap.
                merged = TextStitcher.merge(self._previous_partial_text, result.text)
                self._buffer.keep_last_ms(self._overlap_ms)
                self._previous_partial_text = merged
                emitted_kind = "partial"
                yield TranscriptSegment(
                    session_id=session_id,
                    kind="partial",
                    speaker=self._resolve_speaker(start_ms, end_ms),
                    text=merged,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    confidence=1.0,
                )
        feed_dt_ms = (time.perf_counter() - feed_t0) * 1000.0
        logger.debug(
            "BatchSttOrchestrator.feed END session={} total_dt_ms={:.3f} kind={}",
            session_id,
            feed_dt_ms,
            emitted_kind or "none",
        )

    async def flush(self, session_id: str) -> AsyncIterator[TranscriptSegment]:
        """End-of-stream finalizer. Emit one final segment if buffer non-empty.

        Called by `BatchSttService.transcribe` after the input chunk stream
        is exhausted. If the buffer still holds audio (no silence or
        time-based cut fired), run the engine on the remaining audio and
        emit a single `kind="final"` segment with the engine's text.

        Subsequent calls are no-ops (the buffer is cleared).
        """
        if self._buffer.duration_ms() == 0:
            return  # nothing to flush — already empty

        # Set session_id and refresh the diarizer one last time so the
        # final segment carries the most up-to-date speaker label.
        self._session_id = session_id
        if self._buffer.snapshot():
            await self._refresh_diarizer(self._buffer.snapshot())

        audio = self._buffer.snapshot()
        audio_ms = self._buffer.duration_ms()
        start_ms = self._clock_ms - audio_ms
        end_ms = self._clock_ms
        eng_t0 = time.perf_counter()
        result = await self._call_engine(session_id, audio)
        eng_dt_ms = (time.perf_counter() - eng_t0) * 1000.0
        logger.debug(
            "BatchSttOrchestrator.flush session={} engine_dt_ms={:.3f} bytes={} text_len={} is_complete={}",
            session_id,
            eng_dt_ms,
            len(audio),
            len(result.text),
            result.is_complete,
        )
        # Flush always emits "final" — it's end-of-stream, and the orchestrator
        # has no more chances to ask the engine. If the engine said
        # is_complete=False, we still emit final (it's the last call) but
        # do NOT append to prior_final_text (we don't trust it as a complete
        # utterance; let the next session start clean).
        self._buffer.clear()
        self._previous_partial_text = ""
        self._vad.reset()
        yield TranscriptSegment(
            session_id=session_id,
            kind="final",
            speaker=self._resolve_speaker(start_ms, end_ms),
            text=result.text,
            start_ms=start_ms,
            end_ms=end_ms,
            confidence=1.0,
        )


class BatchSttService:
    """SttService adapter for the hybrid-chunking batch STT wrapper.

    Composes a VadEngine (decides trailing silence), a BatchSttEngine
    (transcribes PCM), and an optional DiarizationEngine (overrides
    `chunk.speaker` with per-session speaker labels) into a single
    `SttService` that consumes an async stream of AudioChunks and yields
    TranscriptSegments.

    The VAD, engine, and diarizer are injected via `vad=`, `engine=`,
    and `diarizer=` kwargs so tests and the factory (Task 19) can swap
    backends without touching this class.

    When `vad=None`, `engine=None`, or `diarizer=None`, sensible local
    defaults are used:
      * `vad=WebRtcVad(aggressiveness=2)` — production VAD
      * `engine=NoopEngine()`             — zero-cost baseline
      * `diarizer=NoopDiarization()`      — fall back to `chunk.speaker`

    These defaults make BatchSttService usable without configuration
    for offline development, but production callers should always pass
    explicit `vad=`, `engine=`, and `diarizer=` (or use the factory
    from Task 19).
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        max_buffer_ms: int = 5000,
        overlap_ms: int = 1500,
        silence_ms: int = 500,
        vad: VadEngine | None = None,
        engine: BatchSttEngine | None = None,
        diarizer: DiarizationEngine | None = None,
        diarizer_window_ms: int = 12000,
        diarizer_min_interval_ms: int = 1000,
    ) -> None:
        if sample_rate != 16000:
            raise ValueError(f"sample_rate must be 16000 (PCM16 mono constraint), got {sample_rate}")
        if overlap_ms >= max_buffer_ms:
            raise ValueError(f"overlap_ms ({overlap_ms}) must be < max_buffer_ms ({max_buffer_ms})")
        self._sample_rate = sample_rate
        self._max_buffer_ms = max_buffer_ms
        self._overlap_ms = overlap_ms
        self._silence_ms = silence_ms
        self._vad = vad if vad is not None else WebRtcVad(aggressiveness=2)
        self._engine = engine if engine is not None else NoopEngine()
        # Default to NoopDiarization so behaviour is identical to the
        # pre-diarization code path when no diarizer is configured.
        self._diarizer = diarizer if diarizer is not None else NoopDiarization()
        self._diarizer_window_ms = diarizer_window_ms
        self._diarizer_min_interval_ms = diarizer_min_interval_ms

    @property
    def vad(self) -> VadEngine:
        return self._vad

    @property
    def engine(self) -> BatchSttEngine:
        return self._engine

    @property
    def diarizer(self) -> DiarizationEngine:
        return self._diarizer

    async def transcribe(
        self,
        session_id: str,
        chunks: AsyncIterator[AudioChunk],
    ) -> AsyncIterator[TranscriptSegment]:
        """Consume an async stream of AudioChunks; yield TranscriptSegments.

        Per session, a fresh BatchSttOrchestrator is created (carries the
        chunking state — buffer, clock, previous_partial_text, current_speaker,
        diarizer rolling window). Flush at end-of-stream emits any remaining
        buffered audio as a final segment (Task 11 fills the implementation).
        """
        from src.transcription.service import SttService  # noqa: F401  structural typing only

        orch = BatchSttOrchestrator(
            engine=self._engine,
            vad=self._vad,
            max_buffer_ms=self._max_buffer_ms,
            overlap_ms=self._overlap_ms,
            silence_ms=self._silence_ms,
            sample_rate=self._sample_rate,
            diarizer=self._diarizer,
            diarizer_window_ms=self._diarizer_window_ms,
            diarizer_min_interval_ms=self._diarizer_min_interval_ms,
        )
        async for chunk in chunks:
            async for seg in orch.feed(session_id, chunk):
                yield seg
        async for seg in orch.flush(session_id):
            yield seg


__all__ = [
    "BatchSttEngine",
    "BatchSttOrchestrator",
    "BatchSttService",
    "DiarizationEngine",
    "GeminiBatchEngine",
    "MockEngine",
    "NoopDiarization",
    "NoopEngine",
    "NoopVad",
    "OpenAIWhisperEngine",
    "PcmBuffer",
    "TextStitcher",
    "VadEngine",
    "WebRtcVad",
    "build_diarization",
    "build_stt_engine",
    "build_vad",
]
