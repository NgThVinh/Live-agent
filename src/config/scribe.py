"""Scribe-domain configuration: memory tier sizes + gatekeeper tuning."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class MemorySettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MEMORY_")

    SHORT_TERM_TURNS: int = 10
    SUMMARIZE_EVERY_N_TURNS: int = 8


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


class PersistentSettings(BaseSettings):
    """Persistent (disk-backed) audit log tuning.

    The persistent store is an append-only JSONL log per session,
    drained from a bounded background queue. Writes are best-effort
    fire-and-forget; the hot pipeline never blocks on disk I/O.
    """

    model_config = SettingsConfigDict(env_prefix="PERSISTENT_")

    DIR: str = "data/persistent"
    QUEUE_CAPACITY: int = 1024
    BATCH_SIZE: int = 50
    BATCH_INTERVAL_MS: int = 250
