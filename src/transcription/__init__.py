"""STT factory + re-exports."""

from __future__ import annotations

from src.config import settings
from src.transcription.mock_stt import MockSttService
from src.transcription.service import NoopSttService, SttService
from src.transcription.silero_vad import SileroVad
from src.transcription.speaker_turn_buffer import SpeakerTurn, SpeakerTurnBuffer


def build_stt_service() -> SttService:
    """Build the STT service selected by config."""
    backend = settings.stt.BACKEND.lower().strip()
    if backend == "mock":
        return MockSttService(chunk_duration_ms=settings.stt.CHUNK_DURATION_MS)
    if backend == "noop":
        return NoopSttService()
    if backend == "deepgram":
        # Imported lazily so the `deepgram-sdk` dependency is only
        # required when Deepgram is actually selected.
        from src.transcription.deepgram_stt import DeepgramSttService

        keywords = _parse_keywords(settings.stt.DEEPGRAM_KEYWORDS)
        return DeepgramSttService(
            api_key=settings.stt.DEEPGRAM_API_KEY,
            model=settings.stt.DEEPGRAM_MODEL,
            language=settings.stt.DEEPGRAM_LANGUAGE,
            sample_rate=settings.stt.DEEPGRAM_SAMPLE_RATE,
            encoding=settings.stt.DEEPGRAM_ENCODING,
            interim=settings.stt.DEEPGRAM_INTERIM,
            utterance_end_ms=settings.stt.DEEPGRAM_UTTERANCE_END_MS,
            keywords=keywords,
        )
    if backend == "gemini":
        # Imported lazily so the `google-genai` dependency is only
        # required when Gemini STT is actually selected.
        from src.transcription.gemini_stt import GeminiSttService

        # Prefer the STT-specific key; fall back to the platform key so
        # a single GEMINI_API_KEY drives both the LLM and the STT.
        api_key = settings.stt.GEMINI_API_KEY or settings.gemini.API_KEY
        return GeminiSttService(
            api_key=api_key,
            model=settings.stt.GEMINI_MODEL,
            language=settings.stt.GEMINI_LANGUAGE,
            sample_rate=settings.stt.GEMINI_SAMPLE_RATE,
            system_instruction=settings.stt.GEMINI_SYSTEM_INSTRUCTION,
        )
    if backend == "batch":
        # Lazy import — the wrapper's `webrtcvad` is only needed when
        # STT_BATCH_VAD=webrtcvad (not for noop). The engine is imported
        # inside build_stt_engine so the heavy deps (httpx, google-genai)
        # stay optional.
        from src.transcription.batch_stt import (
            BatchSttService,
            build_diarization,
            build_stt_engine,
            build_vad,
        )

        vad_kwargs: dict = {"sample_rate": settings.stt.BATCH_SAMPLE_RATE}
        if settings.stt.BATCH_VAD == "silero":
            vad_kwargs["threshold"] = settings.stt.BATCH_VAD_SILERO_THRESHOLD
        else:
            vad_kwargs["aggressiveness"] = settings.stt.BATCH_VAD_AGGRESSIVENESS
        vad = build_vad(settings.stt.BATCH_VAD, **vad_kwargs)
        engine_kwargs: dict = {
            "model": settings.stt.BATCH_MODEL,
            "language": settings.stt.BATCH_LANGUAGE,
            "sample_rate": settings.stt.BATCH_SAMPLE_RATE,
            "timeout_s": settings.stt.BATCH_TIMEOUT_S,
        }
        if settings.stt.BATCH_ENGINE == "openai-whisper":
            engine_kwargs["api_key"] = settings.stt.BATCH_API_KEY
            engine_kwargs["base_url"] = settings.stt.BATCH_BASE_URL
        elif settings.stt.BATCH_ENGINE == "gemini":
            # Prefer the STT-specific key; fall back to the platform
            # GEMINI_API_KEY so a single GEMINI_API_KEY drives both.
            engine_kwargs["api_key"] = settings.stt.BATCH_API_KEY or settings.gemini.API_KEY
        elif settings.stt.BATCH_ENGINE == "mock":
            scripts_raw = settings.stt.BATCH_MOCK_SCRIPTS
            engine_kwargs["scripts"] = [s.strip() for s in scripts_raw.split(",") if s.strip()] if scripts_raw else None
        engine = build_stt_engine(settings.stt.BATCH_ENGINE, **engine_kwargs)
        # Diarizer is independently configurable from the STT engine.
        # `noop` is the safe default (no extra deps, no model load).
        # `pyannote` requires the [diarization] extra.
        # `pyannote-api` is the hosted pyannote.ai HTTP API — just an
        # API key, no model weights, no GPU, no system deps.
        diarizer_kwargs: dict = {
            "model": settings.stt.BATCH_DIARIZATION_MODEL,
            "window_ms": settings.stt.BATCH_DIARIZATION_WINDOW_MS,
            "min_interval_ms": settings.stt.BATCH_DIARIZATION_MIN_INTERVAL_MS,
        }
        if settings.stt.BATCH_DIARIZATION == "pyannote":
            # Self-hosted: HF auth token (falls back to PYANNOTE_AUTH_TOKEN / HUGGING_FACE_HUB_TOKEN).
            diarizer_kwargs["auth_token"] = settings.stt.BATCH_DIARIZATION_AUTH_TOKEN
            # Local impl pre-computes its rolling PCM at construction time,
            # so it needs the sample rate up-front.
            diarizer_kwargs["sample_rate"] = settings.stt.BATCH_SAMPLE_RATE
        elif settings.stt.BATCH_DIARIZATION == "pyannote-api":
            # Hosted: Bearer token (falls back to PYANNOTE_API_KEY env).
            import os

            diarizer_kwargs["api_key"] = settings.stt.BATCH_DIARIZATION_API_KEY or os.environ.get(
                "PYANNOTE_API_KEY", ""
            )
            diarizer_kwargs["base_url"] = settings.stt.BATCH_DIARIZATION_API_BASE_URL
            diarizer_kwargs["model"] = settings.stt.BATCH_DIARIZATION_API_MODEL
            diarizer_kwargs["timeout_s"] = settings.stt.BATCH_DIARIZATION_API_TIMEOUT_S
            diarizer_kwargs["poll_timeout_s"] = settings.stt.BATCH_DIARIZATION_API_POLL_TIMEOUT_S
            diarizer_kwargs["min_submit_window_ms"] = settings.stt.BATCH_DIARIZATION_API_MIN_SUBMIT_WINDOW_MS
        diarizer = build_diarization(settings.stt.BATCH_DIARIZATION, **diarizer_kwargs)
        return BatchSttService(
            sample_rate=settings.stt.BATCH_SAMPLE_RATE,
            max_buffer_ms=settings.stt.BATCH_MAX_BUFFER_MS,
            overlap_ms=settings.stt.BATCH_OVERLAP_MS,
            silence_ms=settings.stt.BATCH_SILENCE_MS,
            vad=vad,
            engine=engine,
            diarizer=diarizer,
            diarizer_window_ms=settings.stt.BATCH_DIARIZATION_WINDOW_MS,
            diarizer_min_interval_ms=settings.stt.BATCH_DIARIZATION_MIN_INTERVAL_MS,
        )
    raise ValueError(f"Unknown STT_BACKEND={backend!r}. Expected 'mock', 'noop', 'deepgram', 'gemini', or 'batch'.")


def _parse_keywords(raw: str) -> list[str]:
    """Parse `"ECG,troponin,A1c"` → `["ECG", "troponin", "A1c"]`.

    Returned as plain strings; the deepgram-sdk picks the right
    representation (`keyterm` for Nova-3, `keywords=KW:boost` for
    Nova-2) and applies an appropriate default boost on our behalf.
    """
    if not raw:
        return []
    out: list[str] = []
    for piece in raw.split(","):
        piece = piece.strip()
        if piece:
            out.append(piece)
    return out


__all__ = [
    "MockSttService",
    "NoopSttService",
    "SileroVad",
    "SpeakerTurn",
    "SpeakerTurnBuffer",
    "SttService",
    "build_stt_service",
]
