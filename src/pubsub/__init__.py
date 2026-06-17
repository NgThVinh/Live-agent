"""Pub/Sub factory + re-exports. Use `from src.pubsub import build_broker, MemoryBroker, RedisBroker`."""

from __future__ import annotations

from src.config import settings
from src.pubsub.broker import (
    MessageBroker,
    Subscription,
    topic_audio,
    topic_form_update,
    topic_insight,
    topic_transcript,
    topic_trigger_llm,
    topic_wildcard,
)
from src.pubsub.memory_broker import MemoryBroker


def build_broker() -> MessageBroker:
    """Construct the configured broker. Defaults to `MemoryBroker` for the POC."""
    backend = settings.pubsub.BACKEND.lower().strip()
    if backend == "memory":
        return MemoryBroker()
    if backend == "redis":
        from src.pubsub.redis_broker import RedisBroker

        return RedisBroker(settings.pubsub.REDIS_URL)
    raise ValueError(
        f"Unknown PUBSUB_BACKEND={backend!r}. Expected 'memory' or 'redis'."
    )


__all__ = [
    "MessageBroker",
    "MemoryBroker",
    "RedisBroker",
    "Subscription",
    "build_broker",
    "topic_audio",
    "topic_transcript",
    "topic_trigger_llm",
    "topic_insight",
    "topic_form_update",
    "topic_wildcard",
]
