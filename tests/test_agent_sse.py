"""SSE handler: POST /sessions/{sid}/agent."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.app import create_app
from src.agents.form_registry import resolve_legacy_form_spec
from src.persistence.session_config import SessionConfig, save_session_config
from src.persistence.jsonl_store import JSONLStore
from src.pubsub import MemoryBroker
from src.schemas.form_update import FormUpdate


@pytest.fixture
async def env(tmp_path: Path, monkeypatch):
    """Build the FastAPI app with a fresh broker, store, and one seeded session."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    # Speed up the live-tail so the keepalive fires immediately and
    # the SSE handler exits within a handful of milliseconds.
    import src.api.v1.agent_sse as agent_sse_mod
    monkeypatch.setattr(agent_sse_mod, "LIVE_TAIL_TIMEOUT_S", 0.05)
    broker = MemoryBroker()
    await broker.start()
    store = JSONLStore(dir=tmp_path / "data")
    await store.start()
    sessions_dir = tmp_path / "sessions"
    app = create_app(
        sessions_dir=sessions_dir,
        persistent_dir=tmp_path / "data",
        broker=broker,
        persistent_store=store,
    )
    cfg = SessionConfig(session_id="s-1", created_at=__import__("datetime").datetime.now(__import__("datetime").UTC), form_type="form.outpatient_exam")
    save_session_config(sessions_dir, cfg)

    # The FastAPI lifespan only runs once we enter a TestClient context.
    # Open one to bootstrap worker_manager + bus, then hand it off.
    client = TestClient(app)
    with client:
        # Wire a bus into the worker manager so the SSE handler can find it.
        form_spec = resolve_legacy_form_spec("form.outpatient_exam")
        bus = await app.state.worker_manager.ensure_bus("s-1", broker, store, form_spec)
        yield client, broker, store, "s-1"
    await store.stop()
    await broker.stop()


def _consume_sse(resp, max_events: int = 5, timeout: float = 2.0) -> list[dict]:
    """Helper: read up to `max_events` SSE frames from a response."""
    out: list[dict] = []
    for raw in resp.iter_lines():
        if not raw:
            continue
        if raw.startswith("event:"):
            kind = raw.split(":", 1)[1].strip()
            # Next non-empty line is data:.
            continue
        if raw.startswith("data:"):
            payload = json.loads(raw.split(":", 1)[1].strip())
            out.append({"event": kind if "kind" not in dir() else kind, "payload": payload})
            # The helper has a quirk: we always pull the last seen event: header.
            # Reset:
            kind = None
            if len(out) >= max_events:
                break
    return out


def test_sse_initial_snapshot_is_empty(env) -> None:
    client, _, _, sid = env
    with client.stream(
        "POST",
        f"/api/v1/sessions/{sid}/agent",
        json={"state": {"components": [], "last_event_offset": None}, "messages": []},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = b"".join(resp.iter_bytes()).decode("utf-8")
    # Should contain at least one STATE_SNAPSHOT (initial replay)
    assert "STATE_SNAPSHOT" in body
    assert "RUN_STARTED" in body
    assert "RUN_FINISHED" in body


async def test_sse_replays_when_offset_stale(env) -> None:
    client, broker, store, sid = env
    # Publish a form_update before connecting.
    await broker.publish(f"form_update.{sid}", FormUpdate(session_id=sid, fields={"chief_complaint": "headache"}))
    # Wait for the JSONL to flush.
    await store._flush_once()

    with client.stream(
        "POST",
        f"/api/v1/sessions/{sid}/agent",
        json={"state": {"components": [], "last_event_offset": None}, "messages": []},
    ) as resp:
        body = b"".join(resp.iter_bytes()).decode("utf-8")
    # Form fields are no longer in the AG-UI snapshot — the Y.Doc is
    # the source of truth, and a future SSE iteration will fetch the
    # form state from YBridge and inject it into the snapshot here.
    # For now, confirm the snapshot still replays without crashing.
    assert "STATE_SNAPSHOT" in body
    assert "chief_complaint" not in body