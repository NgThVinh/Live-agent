"""Pub/Sub broker configuration. Two backends: `memory` (POC) and `redis` (scale)."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class PubSubSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PUBSUB_")

    BACKEND: str = "memory"  # `memory` or `redis`
    REDIS_URL: str = "redis://localhost:6379/0"
