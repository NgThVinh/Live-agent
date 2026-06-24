"""`LiveKitRoomManager` — refcounted registry of `SessionBridge`s.

One bridge per `session_id`. Multiple participants in the same session
(e.g., a browser tab + a test publisher + an analyst view) all share
the same bridge; the bridge closes only when the last participant
releases.

Concurrency
-----------
`ensure_session` is called from FastAPI endpoints that may race for
the same `session_id`. We use a per-session asyncio.Lock stored next
to the bridge in `_entries` so two coroutines calling `ensure_session`
concurrently observe the same instance. The factory runs at most once
per `session_id` until the bridge is closed.

The manager itself is process-global. It is started in the FastAPI
lifespan and closed at shutdown.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

# Avoid a hard import of RoomPublisher here to keep this module
# import-time cheap (RoomPublisher pulls livekit.rtc + livekit.api).
# The TYPE_CHECKING import below is documentation only.
from typing import TYPE_CHECKING, Any

from src.logger import logger
from src.pubsub import MessageBroker
from src.transcription.room_bridge import SessionBridge

if TYPE_CHECKING:
    from src.livekit.publisher import RoomPublisher


# What `bridge_factory` produces. We type it as `SessionBridge` for
# the production wiring; tests pass a fake. The factory receives the
# `(session_id, url, api_key, api_secret)` and must return a started
# bridge.
BridgeFactory = Callable[
    [str],
    Awaitable[SessionBridge],
]


@dataclass
class _Entry:
    """Per-session state inside the manager."""

    bridge: SessionBridge
    refcount: int
    lock: asyncio.Lock
    publisher: RoomPublisher | None = None
    publisher_refcount: int = 0


class LiveKitRoomManager:
    """Owns `SessionBridge` instances keyed by `session_id`."""

    def __init__(
        self,
        *,
        url: str,
        api_key: str,
        api_secret: str,
        broker: MessageBroker,
        http_session: Any | None = None,
        bridge_factory: BridgeFactory | None = None,
        form_extraction_worker: object | None = None,
        persistent_store: object | None = None,
    ) -> None:
        self._url = url
        self._api_key = api_key
        self._api_secret = api_secret
        self._broker = broker
        # Optional shared aiohttp.ClientSession. Passed into the Deepgram
        # plugin so it doesn't try to fetch one from the agent-worker
        # `http_context` (which only works inside a livekit-agents job).
        # The caller owns the session lifecycle; the manager just holds
        # a reference for `_default_factory`.
        self._http_session = http_session
        # Default factory builds a real SessionBridge. Tests override.
        self._factory: BridgeFactory = bridge_factory or self._default_factory
        # Optional workers/store forwarded to SessionBridge.create by
        # `_default_factory`. Kept as opaque `object` types to avoid
        # pulling their concrete modules into the manager's import
        # graph. Tests that pass a custom `bridge_factory` ignore these.
        self._form_extraction = form_extraction_worker
        self._persistent = persistent_store

        # Per-session state. Plain dict — guarded by `_global_lock` for
        # membership operations, and by per-entry locks for refcount
        # mutations.
        self._entries: dict[str, _Entry] = {}
        self._global_lock = asyncio.Lock()
        self._closed = False

    async def _default_factory(self, session_id: str) -> SessionBridge:
        """Build a real `SessionBridge`. Does NOT call `start()` —
        `ensure_session` does that after registration."""
        # STT is built per-bridge so each session gets its own stream.
        # The factory import is deferred to avoid a circular import at
        # module load (settings → factory → bridge → manager).
        from src.config import settings
        from src.transcription.factory import build_stt

        stt = build_stt(settings, http_session=self._http_session)
        return await SessionBridge.create(
            session_id,
            url=self._url,
            api_key=self._api_key,
            api_secret=self._api_secret,
            stt=stt,
            broker=self._broker,
            activity_recorder=lambda *_args, **_kwargs: None,
            form_extraction_worker=self._form_extraction,
            persistent_store=self._persistent,
        )

    async def ensure_session(self, session_id: str) -> SessionBridge:
        """Return the bridge for `session_id`, building one if needed.

        Refcount is bumped. Concurrent callers see the same instance.
        """
        if self._closed:
            raise RuntimeError("LiveKitRoomManager is closed")

        # Fast path — already built.
        entry = self._entries.get(session_id)
        if entry is not None:
            entry.refcount += 1
            logger.debug(
                "ensure_session hit: session={} refcount={}",
                session_id,
                entry.refcount,
            )
            return entry.bridge

        # Slow path — build under the global lock so concurrent callers
        # don't double-build.
        async with self._global_lock:
            entry = self._entries.get(session_id)
            if entry is not None:
                entry.refcount += 1
                return entry.bridge

            bridge = await self._factory(session_id)
            await bridge.start()
            entry = _Entry(bridge=bridge, refcount=1, lock=asyncio.Lock())
            self._entries[session_id] = entry
            logger.info(
                "ensure_session built: session={} refcount={}",
                session_id,
                entry.refcount,
            )
            return bridge

    async def release_session(self, session_id: str) -> None:
        """Decrement refcount; close the bridge when it reaches 0.

        Unknown session_id is a no-op (idempotent — clients may double-release).
        """
        entry = self._entries.get(session_id)
        if entry is None:
            logger.debug("release_session on unknown session={}", session_id)
            return

        async with entry.lock:
            entry.refcount -= 1
            if entry.refcount > 0:
                logger.debug(
                    "release_session decremented: session={} refcount={}",
                    session_id,
                    entry.refcount,
                )
                return

            # Refcount hit 0 — close + drop.
            logger.info("release_session closing: session={}", session_id)
            try:
                await entry.bridge.aclose()
            finally:
                self._entries.pop(session_id, None)

    async def aclose(self) -> None:
        """Close every bridge. Idempotent."""
        if self._closed:
            return
        self._closed = True
        logger.info("LiveKitRoomManager closing {} bridge(s)", len(self._entries))
        for session_id in list(self._entries.keys()):
            entry = self._entries.pop(session_id)
            try:
                await entry.bridge.aclose()
            except Exception as exc:
                logger.warning("Error closing bridge for {}: {}", session_id, exc)

    def active_sessions(self) -> list[str]:
        """Snapshot of currently-open session_ids."""
        return sorted(self._entries.keys())

    def get(self, session_id: str) -> SessionBridge | None:
        """Return the bridge for `session_id` without building one.

        Returns `None` if no bridge is registered (or it just closed).
        """
        entry = self._entries.get(session_id)
        return entry.bridge if entry is not None else None

    # ---- Publisher side -------------------------------------------------

    async def ensure_publisher(self, session_id: str) -> RoomPublisher:
        """Return (or build + start) the `RoomPublisher` for this session.

        Like the bridge, the publisher is refcounted. Test endpoints
        call `release_publisher` when they're done pushing. The bridge
        itself does not hold a publisher refcount — publishers are
        independent of bridges (a test may publish without a bridge
        existing yet).
        """
        if self._closed:
            raise RuntimeError("LiveKitRoomManager is closed")

        async with self._global_lock:
            entry = self._entries.get(session_id)
            if entry is None:
                # No bridge yet — publishers can still exist standalone.
                entry = _Entry(
                    bridge=None,  # type: ignore[arg-type]
                    refcount=0,
                    lock=asyncio.Lock(),
                )
                self._entries[session_id] = entry
            if entry.publisher is None:
                from src.livekit.publisher import RoomPublisher

                pub = RoomPublisher(
                    session_id=session_id,
                    url=self._url,
                    api_key=self._api_key,
                    api_secret=self._api_secret,
                )
                await pub.start()
                entry.publisher = pub
                entry.publisher_refcount = 1
                logger.info(
                    "ensure_publisher built: session={} refcount=1",
                    session_id,
                )
            else:
                entry.publisher_refcount += 1
                logger.debug(
                    "ensure_publisher hit: session={} refcount={}",
                    session_id,
                    entry.publisher_refcount,
                )
            return entry.publisher

    async def release_publisher(self, session_id: str) -> None:
        """Decrement publisher refcount; close the publisher at 0."""
        entry = self._entries.get(session_id)
        if entry is None or entry.publisher is None:
            return
        entry.publisher_refcount -= 1
        if entry.publisher_refcount > 0:
            return
        # Refcount hit 0 — close the publisher and (if no bridge either)
        # evict the entry entirely.
        try:
            await entry.publisher.aclose()
        finally:
            entry.publisher = None
            entry.publisher_refcount = 0
            if entry.bridge is None and entry.refcount == 0:
                self._entries.pop(session_id, None)
        logger.info("release_publisher closed: session={}", session_id)