"""Tests for the `/api/v1/status` endpoint after the LiveKit refactor."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient


@dataclass
class _FakeBridge:
    """Stand-in for `SessionBridge` exposing only what the status surface reads."""

    frames_received: int = 0
    closed: bool = False
    room_connected: bool = True
    adapter_alive: bool = True

    def snapshot(self) -> dict[str, object]:
        return {
            "room_connected": self.room_connected,
            "audio_frames_received": self.frames_received,
            "recognize_stream_alive": self.adapter_alive,
            "closed": self.closed,
        }


class _FakeLiveKitManager:
    def __init__(self, *, configured: bool = True) -> None:
        self._bridges: dict[str, _FakeBridge] = {
            "s1": _FakeBridge(frames_received=42),
            "s2": _FakeBridge(frames_received=7, closed=True),
        }
        self._configured = configured

    def active_sessions(self) -> list[str]:
        return list(self._bridges.keys())

    def get(self, sid: str) -> _FakeBridge | None:
        return self._bridges.get(sid)


@pytest.fixture
def client() -> TestClient:
    from src.app import create_app

    app = create_app()
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def running_client(monkeypatch: pytest.MonkeyPatch):
    """Yields a TestClient whose lifespan has run — required so
    `app.state.worker_manager` exists. Tests can still swap out
    `app.state.livekit_manager` afterwards.

    Strips `LIVEKIT_*` env before lifespan so the app boots in
    "unconfigured" mode by default. Tests that need configured LiveKit
    set those vars + reset the singleton themselves.
    """
    monkeypatch.delenv("LIVEKIT_URL", raising=False)
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)
    # Reset the singleton BEFORE the lifespan reads it.
    from src.config import settings
    from src.config.livekit import LiveKitSettings

    settings.livekit = LiveKitSettings()

    from src.app import create_app

    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def test_status_includes_livekit_section(running_client: TestClient) -> None:
    fake = _FakeLiveKitManager()
    running_client.app.state.livekit_manager = fake

    resp = running_client.get("/api/v1/status")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "livekit" in body
    assert body["livekit"]["configured"] is False
    sessions = body["livekit"]["sessions"]
    assert {s["session_id"] for s in sessions} == {"s1", "s2"}

    by_id = {s["session_id"]: s for s in sessions}
    assert by_id["s1"]["bridge"]["audio_frames_received"] == 42
    assert by_id["s1"]["bridge"]["room_connected"] is True
    assert by_id["s1"]["bridge"]["recognize_stream_alive"] is True
    assert by_id["s1"]["bridge"]["closed"] is False
    assert by_id["s2"]["bridge"]["closed"] is True


def test_status_livekit_section_empty_when_no_sessions(
    running_client: TestClient,
) -> None:
    fake = _FakeLiveKitManager()
    fake._bridges.clear()
    running_client.app.state.livekit_manager = fake

    resp = running_client.get("/api/v1/status")
    assert resp.status_code == 200
    assert resp.json()["livekit"]["sessions"] == []