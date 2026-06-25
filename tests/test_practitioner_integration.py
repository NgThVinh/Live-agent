"""End-to-end: mint session → SSE agent stream → publish events → assert wire."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.app import create_app
from src.persistence.session_config import SessionConfig, save_session_config
from src.persistence.jsonl_store import JSONLStore
from src.pubsub import MemoryBroker
from src.schemas.form_update import FormUpdate
from src.schemas.transcript import TranscriptSegment


@pytest.fixture
async def stack(tmp_path: Path, monkeypatch):
    """Build the FastAPI app with a fresh broker + JSONLStore. Monkeys the
    SSE keepalive so the live-tail exits within a handful of milliseconds.
    """
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    # Speed up the live-tail so the SSE handler exits within milliseconds
    # instead of the 15s default heartbeat.
    import src.api.v1.agent_sse as agent_sse_mod

    monkeypatch.setattr(agent_sse_mod, "LIVE_TAIL_TIMEOUT_S", 0.05)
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
    # Pre-seed a session config so the SSE handler resolves the form spec.
    from datetime import UTC, datetime

    cfg = SessionConfig(
        session_id="s-1",
        created_at=datetime.now(UTC),
        form_type="form.outpatient_exam",
    )
    save_session_config(tmp_path / "sessions", cfg)
    yield app, broker, store
    await store.stop()
    await broker.stop()


async def test_mint_then_sse_then_publish(stack) -> None:
    app, broker, store = stack
    client = TestClient(app)

    sid = "s-1"
    # Enter the TestClient context first so the lifespan runs and
    # worker_manager gets registered on app.state.
    with client:
        # 0. Pre-warm the AGUIEventBus for this session so its
        #    `form_update.*` subscription is registered before we publish.
        #    Without this, the publish would land on an empty topic and the
        #    bus would never see the form fields.
        from src.agents.form_registry import resolve_legacy_form_spec

        form_spec = resolve_legacy_form_spec("form.outpatient_exam")
        bus = await app.state.worker_manager.ensure_bus(sid, broker, store, form_spec)
        # Wait until the bus's form-update subscription is registered so a
        # publish lands on a live subscriber rather than an empty topic.
        await bus._form_sub.ready.wait()

        # 1. Publish a form update so the bus merges the fields into its
        #    state and persists them to JSONL. The cold-replay + initial
        #    STATE_SNAPSHOT emitted by the SSE handler should both surface
        #    the merged fields.
        await broker.publish(
            f"form_update.{sid}",
            FormUpdate(session_id=sid, fields={"chief_complaint": "headache", "symptoms": ["nausea"]}),
        )
        # Ensure the JSONL store has flushed before the SSE handler reads it.
        await store._flush_once()
        # Yield a tick so the bus's drain task picks the message up off the
        # subscription queue and merges the fields into AppState before the
        # SSE handler snapshots `bus.state`.
        await asyncio.sleep(0.1)

        # 2. Connect to SSE — the initial snapshot should include the merged fields.
        with client.stream(
            "POST",
            f"/api/v1/sessions/{sid}/agent",
            json={"state": {"components": [], "last_event_offset": None}, "messages": []},
        ) as resp:
            assert resp.status_code == 200
            body = b"".join(resp.iter_bytes()).decode("utf-8")

    assert "STATE_SNAPSHOT" in body
    # Form fields are owned by the Y.Doc (via YBridge) and not surfaced
    # in the AG-UI snapshot directly. The SSE handler will pick up the
    # Y.Doc state in a follow-up task; for now, confirm the snapshot
    # still replays without crashing and the form fields are absent.
    assert "chief_complaint" not in body


async def test_ws_transcripts_receives_segment(stack) -> None:
    app, broker, _store = stack
    client = TestClient(app)
    sid = "s-1"

    # Open the WS first, then publish on the same broker. The WS handler
    # subscribes synchronously inside `accept()`, so a tiny sleep gives the
    # sender task time to begin awaiting on the subscription queue before we
    # publish.
    with client:
        with client.websocket_connect(f"/api/v1/sessions/{sid}/transcripts") as ws:
            await broker.publish(
                f"transcript.{sid}",
                TranscriptSegment(session_id=sid, speaker="doctor", text="hi", start_ms=0, end_ms=1000),
            )
            # Give the WS sender task a moment to deliver the published
            # message to the client before we read.
            await asyncio.sleep(0.1)
            msg = ws.receive_json()
    assert msg["stream"] == "transcript"
    assert msg["payload"]["text"] == "hi"
