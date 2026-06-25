"""WS /sessions/{sid}/transcripts."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession

from src.app import create_app
from src.persistence.session_config import SessionConfig, save_session_config
from src.persistence.jsonl_store import JSONLStore
from src.pubsub import MemoryBroker
from src.schemas.transcript import TranscriptSegment


@pytest.fixture
async def env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    broker = MemoryBroker()
    await broker.start()
    store = JSONLStore(dir=tmp_path / "data")
    await store.start()
    app = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=tmp_path / "data",
        broker=broker,
        persistent_store=store,
    )
    cfg = SessionConfig(session_id="s-1", created_at=__import__("datetime").datetime.now(__import__("datetime").UTC), form_type="form.outpatient_exam")
    save_session_config(tmp_path / "sessions", cfg)
    yield app, broker, "s-1"
    await store.stop()
    await broker.stop()


async def test_transcripts_ws_receives_segment(env) -> None:
    app, broker, sid = env
    client = TestClient(app)
    with client:
        with client.websocket_connect(f"/api/v1/sessions/{sid}/transcripts") as ws:  # type: ignore[arg-type]
            await broker.publish(f"transcript.{sid}", TranscriptSegment(
                session_id=sid, speaker="doctor", text="hi", start_ms=0, end_ms=1000,
            ))
            msg = ws.receive_json()
            assert msg["stream"] == "transcript"
            assert msg["payload"]["text"] == "hi"
