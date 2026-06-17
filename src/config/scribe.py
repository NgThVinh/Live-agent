"""Scribe-domain configuration: memory tier sizes + STT mock cadence."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class MemorySettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MEMORY_")

    SHORT_TERM_TURNS: int = 10
    SUMMARIZE_EVERY_N_TURNS: int = 8


class SttSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STT_")

    BACKEND: str = "mock"  # `mock` or `noop`
    CHUNK_DURATION_MS: int = 600
