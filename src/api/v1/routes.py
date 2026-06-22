"""Plain HTTP routes for v1 — health, sessions, memory inspection."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from src.logger import logger
from src.memory import MemoryStore
from src.pubsub import MessageBroker
from src.workers.stt_worker import SttWorker

router = APIRouter(tags=["v1"])


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/sessions/{session_id}/memory")
async def get_memory(request: Request, session_id: str) -> dict[str, object]:
    """Inspect a session's three-tier memory. Useful for the demo UI and tests."""
    memory: MemoryStore = request.app.state.worker_manager.memory
    snap = await memory.snapshot(session_id)
    return {
        "session_id": session_id,
        "short_term": [t.model_dump() for t in snap.short_term],
        "mid_term": [s.model_dump() for s in snap.mid_term],
        "long_term": [f.model_dump() for f in snap.long_term],
    }


@router.delete("/sessions/{session_id}/memory")
async def reset_memory(request: Request, session_id: str) -> dict[str, str]:
    memory: MemoryStore = request.app.state.worker_manager.memory
    await memory.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@router.get("/sessions")
async def list_sessions(request: Request) -> dict[str, list[str]]:
    """Return session ids we currently hold memory for."""
    memory: MemoryStore = request.app.state.worker_manager.memory
    return {"sessions": list(memory._short.keys())}  # noqa: SLF001 (introspection)


@router.get("/sessions/{session_id}/stt-buffer")
async def get_stt_buffer(request: Request, session_id: str) -> dict[str, object]:
    """Inspect the per-speaker STT turn buffer for one session.

    Returns the pending partials currently buffered for `(session_id,
    speaker)` pairs — these are the `kind="partial"` segments that the
    `SpeakerTurnBuffer` is stitching together until the matching final
    arrives. Each entry is read-only and reflects a snapshot at request
    time; consumers (debug UI) should poll this endpoint at ~500 ms
    while the STT stage is selected.

    Returns an empty list (and `exists: false`) when no STT worker has
    been spun up yet for this session — i.e. no audio chunks have been
    ingested.
    """
    manager = request.app.state.worker_manager
    stt_worker: SttWorker | None = manager._stt_workers.get(session_id)  # noqa: SLF001
    if stt_worker is None:
        return {
            "session_id": session_id,
            "exists": False,
            "running": False,
            "last_activity_age_s": None,
            "counters": {},
            "entries": [],
        }
    snap = stt_worker.snapshot()
    return {
        "session_id": session_id,
        "exists": True,
        "running": snap.get("running", False),
        "last_activity_age_s": snap.get("last_activity_age_s"),
        "counters": snap.get("counters", {}),
        "entries": stt_worker._turn_buffer.snapshot(session_id),  # noqa: SLF001
    }
