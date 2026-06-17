"""Redis-backed broker. Enable with `PUBSUB_BACKEND=redis` + the `redis` extra.

Uses a `pubsub` connection per subscriber and a small wrapper for publishes.
For scale-out, each worker process gets its own connection.

If the `redis` package isn't installed, the import-time error is loud and
clear, but the broker module is only loaded if the user opts in.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel

from src.logger import logger
from src.pubsub.broker import MessageBroker, Subscription


def _topic_matches(pattern: str, topic: str) -> bool:
    """Tiny glob: trailing `*` is a prefix match; otherwise exact."""
    if pattern == topic:
        return True
    if pattern.endswith("*"):
        return topic.startswith(pattern[:-1])
    return False


def _serialize(message: BaseModel) -> str:
    return message.model_dump_json()


def _deserialize(payload: str) -> BaseModel:
    # We don't know the concrete type on the wire. Callers must pass a
    # type hint to the subscription. For the broker layer we hand back
    # a dict and let the consumer rehydrate via the right model.
    # This is a known limitation of type-erased JSON. The MemoryBroker
    # keeps the original BaseModel instance, which is faster.
    raise NotImplementedError(
        "RedisBroker yields raw dicts; consumers should wrap with `TypeAdapter(T).validate_python`."
    )


class RedisBroker(MessageBroker):
    """Redis pub/sub bridge. See module docstring for trade-offs."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._redis: Any = None
        self._started = False
        # Tracks active subs so we can clean up.
        self._subs: list[RedisSubscription] = []

    async def start(self) -> None:
        if self._started:
            return
        try:
            import redis.asyncio as redis  # type: ignore[import-not-found]
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "Redis support requires the `redis` optional extra. "
                "Install with: `uv add --optional redis 'redis[hiredis]'`"
            ) from e
        self._redis = redis.from_url(self._url, decode_responses=True)
        # Smoke-test the connection eagerly.
        await self._redis.ping()
        self._started = True
        logger.info("RedisBroker connected to {}", self._url)

    async def stop(self) -> None:
        for sub in list(self._subs):
            await sub._close()
        self._subs.clear()
        if self._redis is not None:
            await self._redis.close()
            self._started = False
        logger.info("RedisBroker stopped")

    async def publish(self, topic: str, message: BaseModel) -> None:
        if not self._started:
            raise RuntimeError("RedisBroker.publish() called before start()")
        await self._redis.publish(topic, _serialize(message))

    def subscribe(self, topic_pattern: str) -> Subscription:
        if not self._started:
            raise RuntimeError("RedisBroker.subscribe() called before start()")
        sub = RedisSubscription(self, topic_pattern)
        self._subs.append(sub)
        return sub

    # Internal hooks for RedisSubscription
    async def _register(self, sub: Subscription) -> None:
        await sub._open(self._redis)  # type: ignore[arg-type]

    async def _unregister(self, sub: Subscription) -> None:
        if isinstance(sub, RedisSubscription):
            await sub._close()
            if sub in self._subs:
                self._subs.remove(sub)


class RedisSubscription(Subscription):
    """Subscription backed by a Redis PubSub object. Yields raw dicts."""

    def __init__(self, broker: RedisBroker, topic_pattern: str) -> None:
        super().__init__(broker, topic_pattern)
        self._pubsub: Any = None
        self._task: asyncio.Task[None] | None = None

    async def _open(self, redis_client: Any) -> None:
        self._pubsub = redis_client.pubsub()
        await self._pubsub.psubscribe(self._pattern)
        self._task = asyncio.create_task(self._pump(), name=f"pubsub:{self._pattern}")

    async def _pump(self) -> None:
        assert self._pubsub is not None
        try:
            async for raw in self._pubsub.listen():
                if raw is None or raw.get("type") not in {"pmessage", "message"}:
                    continue
                data = raw.get("data")
                if data is None:
                    continue
                if isinstance(data, bytes):
                    data = data.decode("utf-8")
                payload = json.loads(data)
                # Wrap raw dict in a tiny envelope so consumers can `.model_dump()` it
                # and rehydrate via the right Pydantic model.
                self._deliver(payload)  # type: ignore[arg-type]
        except asyncio.CancelledError:
            raise
        except Exception:  # pragma: no cover
            logger.exception("RedisSubscription pump crashed for {}", self._pattern)

    async def _close(self) -> None:
        self._closed = True
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        if self._pubsub is not None:
            try:
                await self._pubsub.unsubscribe()
                await self._pubsub.close()
            except Exception:  # noqa: BLE001
                pass

    # Yield raw dicts (subclasses of `BaseModel` would need rehydration).
    async def __aiter__(self) -> AsyncIterator[dict[str, Any]]:  # type: ignore[override]
        while not self._closed:
            msg = await self._queue.get()
            yield msg  # type: ignore[misc]
