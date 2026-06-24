"""Tests for the refactored `/api/v1/test/upload-audio` endpoint."""

from __future__ import annotations

import base64
import io
import struct
import wave
from dataclasses import dataclass, field

import pytest
from fastapi.testclient import TestClient


def _build_wav_b64(duration_s: float = 0.5, sample_rate: int = 16000) -> str:
    """Build a small WAV (sine wave at 440 Hz) as base64."""
    n_samples = int(duration_s * sample_rate)
    # 16-bit signed PCM mono
    samples = bytearray()
    import math

    for i in range(n_samples):
        v = int(0.3 * 32767 * math.sin(2 * math.pi * 440 * i / sample_rate))
        samples += struct.pack("<h", v)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(bytes(samples))
    return base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass
class _FakePublisher:
    pushed: list = field(default_factory=list)

    async def push_frame(self, frame) -> None:  # type: ignore[no-untyped-def]
        self.pushed.append(frame)


class _FakeLiveKitManager:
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
    return TestClient(app, raise_server_exceptions=False)


def test_upload_publishes_pcm_frames_through_publisher(client: TestClient) -> None:
    """The endpoint decodes WAV → slices into frames → publishes them."""
    fake_mgr = _FakeLiveKitManager()
    client.app.state.livekit_manager = fake_mgr

    wav_b64 = _build_wav_b64(duration_s=0.3, sample_rate=16000)
    resp = client.post(
        "/api/v1/test/upload-audio",
        json={
            "session_id": "s1",
            "audio_b64": wav_b64,
            "speaker": "agent",
            "chunk_ms": 100,
            "pace_ms": 0,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["session_id"] == "s1"
    assert body["sample_rate"] == 16000
    # 300 ms / 100 ms = 3 chunks
    assert body["chunks_published"] == 3
    assert len(fake_mgr.publisher.pushed) == 3
    # Each frame is 16 kHz mono
    for f in fake_mgr.publisher.pushed:
        assert f.sample_rate == 16000
        assert f.num_channels == 1


def test_upload_rejects_invalid_base64(client: TestClient) -> None:
    fake_mgr = _FakeLiveKitManager()
    client.app.state.livekit_manager = fake_mgr
    resp = client.post(
        "/api/v1/test/upload-audio",
        json={
            "session_id": "s1",
            "audio_b64": "@@@not-base64@@@",
            "chunk_ms": 100,
        },
    )
    assert resp.status_code == 400


def test_upload_releases_publisher_in_finally(client: TestClient) -> None:
    """`release_publisher` fires in `finally` even when the upload fails."""
    fake_mgr = _FakeLiveKitManager()
    client.app.state.livekit_manager = fake_mgr
    resp = client.post(
        "/api/v1/test/upload-audio",
        json={
            "session_id": "s1",
            "audio_b64": "AAAA",  # invalid base64 → 400 → exception path
            "chunk_ms": 100,
        },
    )
    # Either 400 (handled invalid base64) or 500 (other exception) or
    # 415 (not a WAV and pydub not installed). All paths run the
    # finally and release the publisher refcount.
    assert resp.status_code in (400, 415, 500)
    assert fake_mgr.release_publisher_calls == ["s1"]