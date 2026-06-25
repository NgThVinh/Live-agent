"""Scribe-domain configuration: memory tier sizes + form-extraction tuning."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class MemorySettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MEMORY_")

    SHORT_TERM_TURNS: int = 10
    SUMMARIZE_EVERY_N_TURNS: int = 8


class FormExtractionSettings(BaseSettings):
    """Tuning for the form-extraction buffer + release gate.

    Owned by `FormExtractionWorker`. Buffers transcript segments and
    releases them when a relevance threshold fires (one of the trigger
    conditions in `FormBuffer`).

    NOTE: The env prefix remains `GATEKEEPER_` for backward compatibility
    with existing deployments; only the Python class was renamed.
    """

    model_config = SettingsConfigDict(env_prefix="GATEKEEPER_")

    MAX_BUFFER_MS: int = 8000
    # Comma-separated, case-insensitive substring match.
    KEYWORDS: str = (
        "pain,ache,pill,history,allergic,pressure,surgery,days,months,years,"
        "fever,cough,breath,chest,headache,dizz,nausea,vomit,bleed,swelling,"
        "đau,sốt,ho,khó thở,chóng mặt,buồn nôn,tiêu chảy,dị ứng,thuốc"
    )
    N_TURNS: int = 5
    SPEAKER_CHANGE_TRIGGERS: bool = True
    INCLUDE_MEMORY_IN_EXTRACTOR: bool = True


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


class YBridgeSettings(BaseSettings):
    """Y.Doc bridge tuning. Snapshots are base64-encoded Y.Doc
    state vectors written to the persistent JSONL every N form
    events so cold start can rebuild the in-memory Y.Doc without
    replaying the full event log."""

    model_config = SettingsConfigDict(env_prefix="YBRIDGE_")

    SNAPSHOT_EVERY: int = 25
