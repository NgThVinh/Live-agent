"""Plain HTTP routes for v1 — health, sessions, memory inspection."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from src.logger import logger
from src.memory import MemoryStore
from src.pubsub import MessageBroker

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
