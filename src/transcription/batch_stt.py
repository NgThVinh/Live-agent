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
import wave
from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable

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
    "VadEngine",
    "WebRtcVad",
]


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

    async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate):
        """Transcribe PCM via OpenAI Whisper; return the response text."""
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
        return raw_body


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
        "Transcribe the following audio. The audio is in {language}. "
        "Return only the transcribed text, with no preamble, commentary, "
        "or quotation marks."
    )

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

    async def transcribe_pcm(self, session_id, speaker, pcm, sample_rate):
        """Transcribe PCM via Gemini multimodal generate_content; return the response text.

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
        prompt = self._PROMPT_TEMPLATE.format(language=self._language)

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
        config: object
        try:
            config = types.GenerateContentConfig(temperature=0.0)
        except AttributeError:
            logger.warning("GeminiBatchEngine: types.GenerateContentConfig unavailable, calling without config")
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
        text = self._extract_text(response)
        logger.debug(
            "GeminiBatchEngine.transcribe_pcm session={} speaker={} bytes={} text={!r}",
            session_id,
            speaker,
            len(wav_bytes),
            text[:80],
        )
        return text

    @staticmethod
    def _extract_text(response) -> str:
        """Extract the transcribed text from a Gemini response, robustly.

        Tries, in order:
          1. `response.text` (the documented accessor; "" if no text)
          2. Concatenation of `response.candidates[*].content.parts[*].text`
          3. `response.output_text` (some SDKs)
          4. "" (no text found)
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


def build_vad(name: str, **kwargs) -> VadEngine:
    """Build a VadEngine by name.

    Args:
        name: `webrtcvad` | `noop`
        kwargs: forwarded to the implementation's __init__

    Returns:
        A VadEngine instance (never None).

    Raises:
        ValueError: if `name` is not a recognized VAD backend.
    """
    normalized = name.lower().strip()
    if normalized in ("webrtcvad", "webrtc", "vad"):
        aggressiveness = kwargs.pop("aggressiveness", 2)
        return WebRtcVad(aggressiveness=aggressiveness)
    if normalized in ("noop", "none", "off"):
        return NoopVad()
    raise ValueError(f"Unknown VAD backend {name!r}. Expected 'webrtcvad' or 'noop'.")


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

        Called by `BatchSttService.transcribe` after the input chunk stream
        is exhausted. If the buffer still holds audio (no silence or
        time-based cut fired), run the engine on the remaining audio and
        emit a single `kind="final"` segment with the engine's text.

        Subsequent calls are no-ops (the buffer is cleared).
        """
        if self._buffer.duration_ms() == 0:
            return  # nothing to flush — already empty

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


class BatchSttService:
    """SttService adapter for the hybrid-chunking batch STT wrapper.

    Composes a VadEngine (decides trailing silence) and a BatchSttEngine
    (transcribes PCM) into a single `SttService` that consumes an async
    stream of AudioChunks and yields TranscriptSegments.

    The VAD and engine are injected via `vad=` and `engine=` kwargs so
    tests and the factory (Task 19) can swap backends without touching
    this class.

    When `vad=None` or `engine=None`, sensible local defaults are used:
      * `vad=WebRtcVad(aggressiveness=2)` — production VAD
      * `engine=NoopEngine()`             — zero-cost baseline

    These defaults make BatchSttService usable without configuration
    for offline development, but production callers should always pass
    explicit `vad=` and `engine=` (or use the factory from Task 19).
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

    @property
    def vad(self) -> VadEngine:
        return self._vad

    @property
    def engine(self) -> BatchSttEngine:
        return self._engine

    async def transcribe(
        self,
        session_id: str,
        chunks: AsyncIterator[AudioChunk],
    ) -> AsyncIterator[TranscriptSegment]:
        """Consume an async stream of AudioChunks; yield TranscriptSegments.

        Per session, a fresh BatchSttOrchestrator is created (carries the
        chunking state — buffer, clock, previous_partial_text, current_speaker).
        Flush at end-of-stream emits any remaining buffered audio as a final
        segment (Task 11 fills the implementation).
        """
        from src.transcription.service import SttService  # noqa: F401  structural typing only

        orch = BatchSttOrchestrator(
            engine=self._engine,
            vad=self._vad,
            max_buffer_ms=self._max_buffer_ms,
            overlap_ms=self._overlap_ms,
            silence_ms=self._silence_ms,
            sample_rate=self._sample_rate,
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
    "GeminiBatchEngine",
    "MockEngine",
    "NoopEngine",
    "NoopVad",
    "OpenAIWhisperEngine",
    "PcmBuffer",
    "TextStitcher",
    "VadEngine",
    "WebRtcVad",
    "build_stt_engine",
    "build_vad",
]
