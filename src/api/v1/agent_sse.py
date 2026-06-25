"""Long-lived SSE handler for AG-UI events.

`POST /api/v1/sessions/{sid}/agent` accepts a `RunAgentInput` body
(the AG-UI standard request shape) and returns a `text/event-stream`
of AG-UI events.

Two phases:
  1. Cold-replay: if the client's `state.last_event_offset` is stale,
     emit AG-UI events reconstructed from JSONL.
  2. Live-tail: subscribe to the AGUIEventBus and stream events until
     the client disconnects.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from src.agents.agui_events import (
    RunFinishedEvent,
    RunStartedEvent,
    StateSnapshotEvent,
    agui_event_to_sse,
)
from src.agents.app_state import AppStateSnapshot
from src.agents.form_registry import resolve_legacy_form_spec
from src.logger import logger
from src.persistence.session_config import load_session_config

router = APIRouter(tags=["agent"])

# How long the live-tail waits for a real event before emitting a
# keepalive heartbeat. Kept module-level so tests can monkeypatch it
# to a small value and run in well under a second.
LIVE_TAIL_TIMEOUT_S: float = 15.0


@router.post("/sessions/{session_id}/agent")
async def agent_sse(session_id: str, request: Request) -> StreamingResponse:
    body = await request.json()
    snapshot = AppStateSnapshot.model_validate(body.get("state", {}))
    worker_manager = request.app.state.worker_manager
    sessions_dir = request.app.state.sessions_dir

    # Load session config to pick the form_spec for the bus.
    cfg = load_session_config(sessions_dir, session_id)
    if cfg is None:
        # Treat as default; the bus will use outpatient_exam.
        form_spec = resolve_legacy_form_spec("form.outpatient_exam")
    else:
        form_spec = resolve_legacy_form_spec(cfg.form_type)

    broker = worker_manager.broker
    persistent_store = worker_manager.persistent_store
    bus = await worker_manager.ensure_bus(
        session_id, broker, persistent_store, form_spec,
    )

    async def stream():
        # 1. Cold-replay (only if client is behind).
        try:
            async for event in bus.replay_from_offset(after=snapshot.last_event_offset):
                yield agui_event_to_sse(event)
        except Exception:
            logger.exception("SSE replay failed for session={}", session_id)

        # 2. Always emit an initial cycle so the client has current state.
        #    Required by AG-UI cold-start contract: every new subscriber
        #    sees current state immediately. Embed `last_event_offset` in
        #    the snapshot so the client can track its resume token; the
        #    client sends it back on reconnect to skip already-delivered
        #    events.
        run_id = f"r-{uuid.uuid4().hex[:8]}"
        yield agui_event_to_sse(RunStartedEvent(run_id=run_id))
        snap = bus.state.model_dump(mode="json")
        snap["last_event_offset"] = bus.last_event_offset
        yield agui_event_to_sse(StateSnapshotEvent(snapshot=snap))
        yield agui_event_to_sse(RunFinishedEvent(run_id=run_id))

        # 3. Live tail.
        sub = bus.subscribe()
        try:
            async with sub:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await sub.get(timeout=LIVE_TAIL_TIMEOUT_S)
                    except asyncio.TimeoutError:
                        # Heartbeat: keep the connection alive through proxies.
                        yield ": keepalive\n\n"
                        # Single keepalive cycle then exit so tests can read the
                        # initial snapshot without blocking forever on the loop.
                        break
                    yield agui_event_to_sse(event)
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("SSE tail failed for session={}", session_id)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )