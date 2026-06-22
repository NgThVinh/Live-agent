"""Scribe-domain configuration: memory tier sizes, STT backends, gatekeeper."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class MemorySettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MEMORY_")

    SHORT_TERM_TURNS: int = 10
    SUMMARIZE_EVERY_N_TURNS: int = 8


class SttSettings(BaseSettings):
    """STT backend selection + Deepgram tuning knobs.

    `BACKEND` selects the implementation:
      * `mock`      — canned clinical dialogue (default; tests + demo UI)
      * `noop`      — drops audio (load tests only)
      * `deepgram`  — real streaming STT against Deepgram Nova-3
      * `gemini`    — Gemini Live API streaming STT
      * `batch`     — simulated-streaming wrapper around a batch STT API
                      (default OpenAI whisper-1) with VAD-driven chunking

    All `DEEPGRAM_*` fields are read by `DeepgramSttService`. The `KEYWORDS`
    field is comma-separated (`ECG,troponin,A1c,metformin,hypertension`) and
    passed to Deepgram as a `keyword:boost` query param (`keywords=ECG:2,…`).
    """

    model_config = SettingsConfigDict(env_prefix="STT_")

    BACKEND: str = "mock"
    CHUNK_DURATION_MS: int = 600

    # ---- Deepgram ----
    DEEPGRAM_API_KEY: str = ""
    DEEPGRAM_MODEL: str = "nova-3"
    DEEPGRAM_LANGUAGE: str = "en"
    DEEPGRAM_SAMPLE_RATE: int = 16000
    DEEPGRAM_ENCODING: str = "linear16"
    DEEPGRAM_INTERIM: bool = True
    DEEPGRAM_UTTERANCE_END_MS: int = 1000
    DEEPGRAM_KEYWORDS: str = ""  # comma-separated, e.g. "ECG,troponin,A1c"

    # ---- Gemini (Live API) ----
    # Used when BACKEND=gemini. Streams PCM to the Gemini Live API and
    # reads back `input_transcription`. Falls back to the platform
    # GEMINI_API_KEY if STT_GEMINI_API_KEY is unset (see the factory).
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash-native-audio-latest"
    GEMINI_LANGUAGE: str = "en"
    GEMINI_SAMPLE_RATE: int = 16000
    # System instruction nudges the model to act as a passive transcriber
    # (the Live API still emits a model turn, which we ignore).
    GEMINI_SYSTEM_INSTRUCTION: str = (
        "You are a silent transcription endpoint. Do not respond, do not comment. Only listen."
    )

    # ---- Batch (VAD + pluggable STT engine) ----
    # Used when BACKEND=batch. Wraps a batch STT API (default: OpenAI
    # whisper-1) in a simulated-streaming loop with a Hybrid Chunking
    # Algorithm: VAD-driven slicing on >=BATCH_SILENCE_MS of silence
    # (Trigger A) + time-based forced overlap at BATCH_MAX_BUFFER_MS
    # (Trigger B). BATCH_VAD selects the VAD impl; BATCH_ENGINE selects
    # the STT impl. NoopEngine/NoopVad are the no-network defaults for
    # offline development and unit tests.
    BATCH_VAD: str = "webrtcvad"  # webrtcvad | silero | noop
    BATCH_ENGINE: str = "openai-whisper"  # openai-whisper | gemini | noop | mock
    BATCH_API_KEY: str = ""  # shared by whisper + gemini
    BATCH_BASE_URL: str = "https://api.openai.com/v1"  # whisper only
    BATCH_MODEL: str = "whisper-1"  # whisper-1, gemini-2.5-flash
    BATCH_LANGUAGE: str = "en"
    BATCH_SAMPLE_RATE: int = 16000
    BATCH_MAX_BUFFER_MS: int = 5000
    BATCH_OVERLAP_MS: int = 1500
    BATCH_SILENCE_MS: int = 500
    BATCH_VAD_AGGRESSIVENESS: int = 2  # webrtcvad only (0-3)
    BATCH_VAD_SILERO_THRESHOLD: float = 0.5  # speech probability threshold (0.0-1.0); silero only
    BATCH_TIMEOUT_S: float = 30.0
    BATCH_MOCK_SCRIPTS: str = ""  # comma-separated scripts for MockEngine

    # ---- Batch diarization (per-session speaker labels) ----
    # Used when BACKEND=batch. Independently configurable from the STT
    # engine so you can mix-and-match: e.g. STT=openai-whisper +
    # diarization=pyannote. The diarizer's labels override chunk.speaker
    # on emitted TranscriptSegment. NoopDiarization is the safe default.
    # `pyannote` (self-hosted) requires the `[diarization]` extra
    # (pyannote.audio + torch + libsndfile1).
    # `pyannote-api` is the hosted pyannote.ai HTTP API — no model
    # weights, no GPU, no system deps; see BATCH_DIARIZATION_API_* below.
    BATCH_DIARIZATION: str = "noop"  # noop | pyannote | pyannote-api
    BATCH_DIARIZATION_MODEL: str = "pyannote/speaker-diarization-3.1"
    BATCH_DIARIZATION_AUTH_TOKEN: str = ""  # falls back to PYANNOTE_AUTH_TOKEN / HUGGING_FACE_HUB_TOKEN
    BATCH_DIARIZATION_WINDOW_MS: int = 12000  # rolling PCM window per session
    BATCH_DIARIZATION_MIN_INTERVAL_MS: int = 1000  # rate-limit the pipeline call

    # ---- Hosted pyannote.ai API (only when BATCH_DIARIZATION=pyannote-api) ----
    # Uses pyannote.ai's hosted API (https://api.pyannote.ai). No model
    # weights, no GPU, no system deps — works in the default lean image.
    # Jobs take 5-30 s and are polled in the background; MIN_INTERVAL_MS
    # above gates SUBMISSIONS, not completions, so 5 s is a sensible
    # upper bound (the self-hosted `pyannote` default of 1 s is too
    # aggressive for a hosted backend).
    BATCH_DIARIZATION_API_KEY: str = ""  # falls back to PYANNOTE_API_KEY env
    BATCH_DIARIZATION_API_BASE_URL: str = "https://api.pyannote.ai"
    BATCH_DIARIZATION_API_MODEL: str = "precision-2"
    BATCH_DIARIZATION_API_TIMEOUT_S: float = 30.0
    BATCH_DIARIZATION_API_POLL_TIMEOUT_S: float = 120.0
    # pyannote's hosted model needs a few seconds of audio to detect
    # turn boundaries; sub-2 s clips reliably return `output.diarization=[]`.
    # The diarizer skips the first submission until the rolling buffer
    # reaches this size, then submits normally.
    BATCH_DIARIZATION_API_MIN_SUBMIT_WINDOW_MS: int = 3000


class GatekeeperSettings(BaseSettings):
    """Semantic Gatekeeper tuning.

    The Gatekeeper buffers transcript segments and only releases a
    `trigger_llm_extraction.<session_id>` payload when the buffer
    crosses `MIN_WORDS` words or contains one of `KEYWORDS`.
    `MAX_BUFFER_MS` is a soft cap so a long uninterrupted utterance
    still flushes eventually.
    """

    model_config = SettingsConfigDict(env_prefix="GATEKEEPER_")

    MIN_WORDS: int = 4
    MAX_BUFFER_MS: int = 8000
    # Comma-separated, case-insensitive substring match.
    # Default covers both English and common Vietnamese clinical terms.
    KEYWORDS: str = (
        "pain,ache,pill,history,allergic,pressure,surgery,days,months,years,"
        "fever,cough,breath,chest,headache,dizz,nausea,vomit,bleed,swelling,"
        "đau,sốt,ho,khó thở,chóng mặt,buồn nôn,tiêu chảy,dị ứng,thuốc"
    )
