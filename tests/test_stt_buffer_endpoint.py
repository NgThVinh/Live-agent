"""Tests for the `/api/v1/sessions/{sid}/stt-buffer` endpoint.

The endpoint reads the per-speaker partial-transcript buffer that the
`STTEventAdapter` builds up from INTERIM_TRANSCRIPT events. The HTTP
shape is dictated by the operator console: the dashboard's
`ProbeInspector` polls this every 500ms while the operator has the
"stt" stage selected.

Two states are worth exercising:
  * `exists=false`  — no live STT bridge for this session
    (no one has joined the LiveKit room, or it has been closed)
  * `exists=true` + `entries=[...]` — bridge is alive and has
    partials buffered (after an interim, before the matching final)

We exercise the endpoint by replacing `app.state.livekit_manager`
with a fake, mirroring `test_status_endpoint.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from src.transcription.event_adapter import SttBufferEntry


@dataclass
class _FakeBridge:
    """Stand-in for `SessionBridge` exposing only what `/stt-buffer` reads."""

    buffer: list[SttBufferEntry]

    def stt_buffer_snapshot(self) -> list[SttBufferEntry]:
        return list(self.buffer)


class _FakeLiveKitManager:
    def __init__(self) -> None:
        self._bridges: dict[str, _FakeBridge] = {}

    def register(self, sid: str, bridge: _FakeBridge) -> None:
        self._bridges[sid] = bridge

    def get(self, sid: str) -> _FakeBridge | None:
        return self._bridges.get(sid)


@pytest.fixture
def running_client(monkeypatch: pytest.MonkeyPatch):
    """Yields a TestClient whose lifespan has run."""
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


def test_stt_buffer_returns_exists_false_when_no_bridge(
    running_client: TestClient,
) -> None:
    """No bridge registered for this session → `exists: false`, no entries."""
    running_client.app.state.livekit_manager = _FakeLiveKitManager()

    resp = running_client.get("/api/v1/sessions/s-ghost/stt-buffer")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body == {"exists": False}


def test_stt_buffer_returns_exists_false_when_manager_missing(
    running_client: TestClient,
) -> None:
    """If `app.state.livekit_manager` was never set (e.g. lifespan
    didn't run), the endpoint still returns a well-formed payload
    rather than 500-ing on an attribute lookup."""
    # Don't set livekit_manager — simulating a partial boot.
    resp = running_client.get("/api/v1/sessions/s-anything/stt-buffer")
    assert resp.status_code == 200
    assert resp.json() == {"exists": False}


def test_stt_buffer_returns_empty_entries_for_live_bridge(
    running_client: TestClient,
) -> None:
    """Bridge exists but no partials in flight → `exists: true, entries: []`."""
    manager = _FakeLiveKitManager()
    manager.register("s-live", _FakeBridge(buffer=[]))
    running_client.app.state.livekit_manager = manager

    resp = running_client.get("/api/v1/sessions/s-live/stt-buffer")
    assert resp.status_code == 200
    body = resp.json()
    assert body["exists"] is True
    assert body["entries"] == []


def test_stt_buffer_returns_partials_for_live_bridge(
    running_client: TestClient,
) -> None:
    """Bridge has buffered partials for two speakers — both surface."""
    manager = _FakeLiveKitManager()
    manager.register(
        "s-live",
        _FakeBridge(
            buffer=[
                SttBufferEntry(
                    speaker="SPEAKER_00",
                    text_preview="how are you feeling to",
                    buffered_chars=21,
                    buffered_words=5,
                    start_ms=1200,
                    end_ms=2500,
                    last_seen_ms=1_700_000_000_000,
                ),
                SttBufferEntry(
                    speaker="SPEAKER_01",
                    text_preview="I'm doing wel",
                    buffered_chars=14,
                    buffered_words=3,
                    start_ms=2600,
                    end_ms=3100,
                    last_seen_ms=1_700_000_000_500,
                ),
            ],
        ),
    )
    running_client.app.state.livekit_manager = manager

    resp = running_client.get("/api/v1/sessions/s-live/stt-buffer")
    assert resp.status_code == 200
    body = resp.json()
    assert body["exists"] is True
    assert len(body["entries"]) == 2
    by_speaker = {e["speaker"]: e for e in body["entries"]}
    assert by_speaker["SPEAKER_00"]["text_preview"] == "how are you feeling to"
    assert by_speaker["SPEAKER_00"]["buffered_chars"] == 21
    assert by_speaker["SPEAKER_00"]["buffered_words"] == 5
    assert by_speaker["SPEAKER_00"]["start_ms"] == 1200
    assert by_speaker["SPEAKER_00"]["end_ms"] == 2500
    assert by_speaker["SPEAKER_01"]["text_preview"] == "I'm doing wel"


def test_stt_buffer_session_id_isolated(running_client: TestClient) -> None:
    """A query for sid A must not see sid B's bridge buffer."""
    manager = _FakeLiveKitManager()
    manager.register(
        "s-A",
        _FakeBridge(
            buffer=[
                SttBufferEntry(
                    speaker="S0", text_preview="A", buffered_chars=1,
                    buffered_words=1, start_ms=0, end_ms=0, last_seen_ms=0,
                ),
            ],
        ),
    )
    manager.register("s-B", _FakeBridge(buffer=[]))
    running_client.app.state.livekit_manager = manager

    resp = running_client.get("/api/v1/sessions/s-A/stt-buffer")
    assert resp.status_code == 200
    body = resp.json()
    assert body["exists"] is True
    assert len(body["entries"]) == 1
    assert body["entries"][0]["speaker"] == "S0"
