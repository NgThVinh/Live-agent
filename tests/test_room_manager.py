"""Tests for `LiveKitRoomManager` — refcounted registry of `SessionBridge`s.

The manager guarantees:
  - `ensure_session(s)` is idempotent: same session_id returns the
    same bridge until refcount hits 0.
  - `release_session(s)` decrements refcount; the bridge closes only
    when the count reaches 0.
  - `aclose()` closes every open bridge.

We inject a fake `bridge_factory` so the tests don't have to wire the
full LiveKit/Deepgram stack. The fake factory also lets us observe
which sessions were constructed (and which were closed).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.pubsub import MemoryBroker
from src.transcription.role_resolver import RoleResolver


@dataclass
class _FakeBridge:
    """Stand-in for `SessionBridge` with the methods the manager touches."""

    session_id: str
    start_called: bool = False
    aclose_called: bool = False
    closed: bool = False

    async def start(self) -> None:
        self.start_called = True

    async def aclose(self) -> None:
        self.aclose_called = True
        self.closed = True


@dataclass
class _FakeFactory:
    """Records every session_id requested and returns a fresh `_FakeBridge`."""

    created: list[str] = field(default_factory=list)
    fail_on: set[str] = field(default_factory=set)

    async def __call__(self, session_id: str, **_: object) -> _FakeBridge:
        if session_id in self.fail_on:
            raise RuntimeError(f"factory refuses to build {session_id}")
        self.created.append(session_id)
        return _FakeBridge(session_id=session_id)


async def _make_manager(
    factory: _FakeFactory, broker: MemoryBroker
) -> "object":  # type: ignore[name-defined]
    from src.livekit.room_manager import LiveKitRoomManager

    return LiveKitRoomManager(
        url="wss://example.livekit.cloud",
        api_key="APIkey1234567890ABCDEFGHIJKLMNOPQR",
        api_secret="APIsecret4567890abcdefghijklmnopqrstuvwxyzAB",
        broker=broker,
        role_resolver=RoleResolver(),
        bridge_factory=factory,  # type: ignore[arg-type]
    )


async def test_ensure_session_returns_same_bridge_for_same_id() -> None:
    """Refcount > 0: re-ensure returns the existing bridge, no new factory call."""
    factory = _FakeFactory()
    broker = MemoryBroker()
    await broker.start()
    mgr = await _make_manager(factory, broker)

    b1 = await mgr.ensure_session("s1")
    b2 = await mgr.ensure_session("s1")
    assert b1 is b2
    assert factory.created == ["s1"]
    await mgr.aclose()
    await broker.stop()


async def test_ensure_session_starts_bridge() -> None:
    """`ensure_session` invokes `start()` so the bridge is connected."""
    factory = _FakeFactory()
    broker = MemoryBroker()
    await broker.start()
    mgr = await _make_manager(factory, broker)

    bridge = await mgr.ensure_session("s1")
    assert bridge.start_called is True
    await mgr.aclose()
    await broker.stop()


async def test_release_session_with_refcount_above_zero_keeps_bridge() -> None:
    """Two ensures, one release: refcount = 1, bridge still alive."""
    factory = _FakeFactory()
    broker = MemoryBroker()
    await broker.start()
    mgr = await _make_manager(factory, broker)

    await mgr.ensure_session("s1")
    await mgr.ensure_session("s1")
    bridge = await mgr.ensure_session("s1")
    await mgr.release_session("s1")
    assert not bridge.aclose_called
    # Same instance still returned
    again = await mgr.ensure_session("s1")
    assert again is bridge
    assert factory.created == ["s1"]  # still no extra factory call
    await mgr.aclose()
    await broker.stop()


async def test_release_session_at_zero_closes_bridge() -> None:
    """Refcount drops to 0 → bridge is closed."""
    factory = _FakeFactory()
    broker = MemoryBroker()
    await broker.start()
    mgr = await _make_manager(factory, broker)

    bridge = await mgr.ensure_session("s1")
    await mgr.release_session("s1")
    assert bridge.aclose_called is True
    assert bridge.closed is True
    # Re-ensuring must rebuild
    factory.created.clear()
    new_bridge = await mgr.ensure_session("s1")
    assert new_bridge is not bridge
    assert factory.created == ["s1"]
    await mgr.aclose()
    await broker.stop()


async def test_release_unknown_session_is_noop() -> None:
    """Releasing a session we never opened must not raise."""
    factory = _FakeFactory()
    broker = MemoryBroker()
    await broker.start()
    mgr = await _make_manager(factory, broker)
    await mgr.release_session("never-opened")
    await mgr.aclose()
    await broker.stop()


async def test_aclose_closes_all_bridges() -> None:
    """`aclose()` closes every open bridge, regardless of refcount."""
    factory = _FakeFactory()
    broker = MemoryBroker()
    await broker.start()
    mgr = await _make_manager(factory, broker)

    b1 = await mgr.ensure_session("s1")
    b2 = await mgr.ensure_session("s2")
    b3 = await mgr.ensure_session("s3")

    await mgr.aclose()

    assert b1.closed is True
    assert b2.closed is True
    assert b3.closed is True
    # No bridges left in the registry
    assert mgr.active_sessions() == []
    await broker.stop()


async def test_active_sessions_lists_open_ids() -> None:
    """`active_sessions()` returns the live session_ids."""
    factory = _FakeFactory()
    broker = MemoryBroker()
    await broker.start()
    mgr = await _make_manager(factory, broker)

    await mgr.ensure_session("s1")
    await mgr.ensure_session("s2")
    assert sorted(mgr.active_sessions()) == ["s1", "s2"]
    await mgr.release_session("s1")
    assert mgr.active_sessions() == ["s2"]
    await mgr.aclose()
    await broker.stop()


async def test_concurrent_ensure_for_same_session_yields_single_bridge() -> None:
    """Two coroutines racing on `ensure_session(s)` must share the same bridge.

    Important: without a lock or singleflight pattern, two coroutines
    could each call the factory and end up with two distinct bridges.
    This test pins the chosen behavior.
    """
    import asyncio

    factory = _FakeFactory()
    broker = MemoryBroker()
    await broker.start()
    mgr = await _make_manager(factory, broker)

    a, b = await asyncio.gather(
        mgr.ensure_session("s1"),
        mgr.ensure_session("s1"),
    )
    assert a is b
    assert factory.created == ["s1"]
    await mgr.aclose()
    await broker.stop()