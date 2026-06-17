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
        "You are a silent transcription endpoint. Do not respond, do not "
        "comment. Only listen."
    )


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