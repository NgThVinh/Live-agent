"""Tests for the refactored `/api/v1/test/push` endpoint.

The endpoint now publishes audio frames through a LiveKit room via
`RoomPublisher`. We don't talk to a real LiveKit server here — instead
we swap in a fake publisher that captures frames so we can verify
the wiring.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from fastapi.testclient import TestClient


@dataclass
class _FakePublisher:
    pushed: list = field(default_factory=list)
    closed: bool = False
    start_called: bool = False

    async def start(self) -> None:
        self.start_called = True

    async def push_frame(self, frame) -> None:  # type: ignore[no-untyped-def]
        self.pushed.append(frame)

    async def aclose(self) -> None:
        self.closed = True


class _FakeLiveKitManager:
    """Captures ensure/release calls and returns a shared `_FakePublisher`."""

    def __init__(self) -> None:
        self.ensure_session_calls: list[str] = []
        self.ensure_publisher_calls: list[str] = []
        self.release_publisher_calls: list[str] = []
        self.publisher = _FakePublisher()

    async def ensure_session(self, sid: str) -> None:
        self.ensure_session_calls.append(sid)

    async def ensure_publisher(self, sid: str) -> _FakePublisher:
        self.ensure_publisher_calls.append(sid)
        return self.publisher

    async def release_publisher(self, sid: str) -> None:
        self.release_publisher_calls.append(sid)


@pytest.fixture
def client() -> TestClient:
    from src.app import create_app

    app = create_app()
    return TestClient(app, raise_server_exceptions=True)


def test_push_publishes_silence_frames_through_publisher(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The endpoint pushes the requested number of frames to the publisher."""
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "APIkey1234567890ABCDEFGHIJKLMNOPQRSTUVWX")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "APIsecret4567890abcdefghijklmnopqrstuvwxyzABC")

    fake_mgr = _FakeLiveKitManager()
    client.app.state.livekit_manager = fake_mgr

    resp = client.post(
        "/api/v1/test/push",
        json={
            "session_id": "s1",
            "turns": 3,
            "chunks_per_turn": 4,
            "chunk_interval_ms": 0,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["session_id"] == "s1"
    assert body["turns"] == 3
    assert body["chunks_published"] == 12
    assert len(fake_mgr.publisher.pushed) == 12

    # ensure_session called once for the session; ensure_publisher called
    # once; release_publisher called once at the end.
    assert fake_mgr.ensure_session_calls == ["s1"]
    assert fake_mgr.ensure_publisher_calls == ["s1"]
    assert fake_mgr.release_publisher_calls == ["s1"]


def test_push_rejects_missing_session_id(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/test/push",
        json={"turns": 1, "chunks_per_turn": 1},
    )
    assert resp.status_code == 422


def test_push_rejects_zero_turns(client: TestClient) -> None:
    fake_mgr = _FakeLiveKitManager()
    client.app.state.livekit_manager = fake_mgr

    resp = client.post(
        "/api/v1/test/push",
        json={"session_id": "s1", "turns": 0, "chunks_per_turn": 1},
    )
    assert resp.status_code == 422


def test_push_releases_publisher_even_on_validation_error(
    client: TestClient,
) -> None:
    """`release_publisher` is in a `finally` block — it fires even if
    the publish loop raises. We trigger that by giving the publisher
    an exception on push."""
    fake_mgr = _FakeLiveKitManager()

    async def _bad_push(_frame) -> None:
        raise RuntimeError("simulated publish failure")

    fake_mgr.publisher.push_frame = _bad_push  # type: ignore[method-assign]

    # Rebuild a client that does NOT re-raise server exceptions, so the
    # request completes normally and we can inspect the response + side
    # effects.
    no_raise = TestClient(client.app, raise_server_exceptions=False)
    no_raise.app.state.livekit_manager = fake_mgr

    resp = no_raise.post(
        "/api/v1/test/push",
        json={
            "session_id": "s1",
            "turns": 1,
            "chunks_per_turn": 1,
            "chunk_interval_ms": 0,
        },
    )
    # We don't care about the status code; the contract is that the
    # publisher refcount gets released.
    assert resp.status_code == 500
    assert fake_mgr.release_publisher_calls == ["s1"]