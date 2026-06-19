"""Service status endpoint.

The dashboard (and any external monitor) calls `/api/v1/status` to
get a single snapshot of the whole pipeline. We deliberately do not
rely on the worker count alone — we also report broker subscription
state, memory occupancy, and Gemini config so a dead component
shows up immediately.
"""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Request

from src.config import settings
from src.logger import logger
from src.memory import MemoryStore
from src.pubsub import MemoryBroker
from src.workers import WorkerManager

router = APIRouter(tags=["status"])

# Track process start time so the UI can show uptime.
_STARTED_AT = time.time()


@router.get("/status")
async def get_status(request: Request) -> dict[str, Any]:
    manager: WorkerManager = request.app.state.worker_manager
    broker = manager.broker
    memory: MemoryStore = manager.memory
    stt = manager.stt

    # ---- broker ----
    broker_info: dict[str, Any] = {"type": type(broker).__name__, "started": broker._started}  # noqa: SLF001
    if isinstance(broker, MemoryBroker):
        broker_info["subscribers"] = [
            {"pattern": s._pattern, "closed": s._closed}  # noqa: SLF001
            for s in broker._subs  # noqa: SLF001
        ]

    # ---- STT ----
    # Surface the provider + model + sample-rate so the dashboard can
    # answer "which engine is transcribing this session right now?"
    # without having to inspect the process.
    stt_info: dict[str, Any] = {"type": type(stt).__name__}
    stt_info.update(manager.stt_provider)
    if hasattr(stt, "_chunk_ms"):
        stt_info["chunk_duration_ms"] = stt._chunk_ms  # noqa: SLF001
    if hasattr(stt, "_dialogue"):
        stt_info["script_lines"] = len(stt._dialogue)  # noqa: SLF001

    # ---- memory ----
    async with memory._lock:  # noqa: SLF001
        sessions = list(memory._short.keys())  # noqa: SLF001
        total_short = sum(len(q) for q in memory._short.values())  # noqa: SLF001
        total_mid = sum(len(s) for s in memory._mid.values())  # noqa: SLF001

    memory_info: dict[str, Any] = {
        "sessions": sessions,
        "session_count": len(sessions),
        "total_short_term_turns": total_short,
        "total_mid_term_summaries": total_mid,
        "short_term_capacity": memory._short_capacity,  # noqa: SLF001
        "summarize_every_n_turns": memory._summarize_every,  # noqa: SLF001
        "long_term_facts": len(memory._long),  # noqa: SLF001
    }

    # ---- workers ----
    # Each entry now includes a `snapshot` from `Worker.snapshot()` —
    # the dashboard's Worker State panel consumes counters + extras
    # to show live per-worker activity (STT buffer state, Gatekeeper
    # pending sessions, Copilot last urgency, etc.).
    global_workers = [
        {
            "name": w.name,
            "running": w._task is not None and not w._task.done(),  # noqa: SLF001
            "snapshot": w.snapshot(),
        }
        for w in manager._global_workers  # noqa: SLF001
    ]
    stt_workers = [
        {
            "session_id": sid,
            "running": w._task is not None and not w._task.done(),  # noqa: SLF001
            "snapshot": w.snapshot(),
            "ingress": manager.session_telemetry(sid),
        }
        for sid, w in manager._stt_workers.items()  # noqa: SLF001
    ]
    # Also surface ingress telemetry for sessions that have an open WS
    # but no STT worker yet (or whose STT worker has died) — these are
    # exactly the "chunks arrive but nothing happens" cases we want the
    # dashboard to catch.
    for sid in manager.all_session_ids():
        if sid in manager._stt_workers:  # noqa: SLF001
            continue
        stt_workers.append(
            {
                "session_id": sid,
                "running": False,
                "snapshot": {
                    "last_activity_at": None,
                    "last_activity_age_s": None,
                    "counters": {},
                    "extras": {},
                },
                "ingress": manager.session_telemetry(sid),
            }
        )

    workers_info: dict[str, Any] = {
        "global": global_workers,
        "stt_sessions": stt_workers,
    }

    # ---- gemini ----
    gemini_info: dict[str, Any] = {
        "configured": bool(settings.gemini.API_KEY),
        "model": settings.gemini.MODEL,
        "model_string": settings.gemini.model_string,
    }

    return {
        "service": {
            "name": settings.app.PROJECT_NAME,
            "version": settings.app.VERSION,
            "env": "development" if settings.app.DEBUG else "production",
            "uptime_s": round(time.time() - _STARTED_AT, 2),
        },
        "broker": broker_info,
        "stt": stt_info,
        "memory": memory_info,
        "workers": workers_info,
        "gemini": gemini_info,
    }


@router.get("/status/refresh")
async def refresh_status(request: Request) -> dict[str, str]:
    """Handy for the UI's 'refresh' button — just returns 200 + timestamp."""
    logger.debug("Status refresh requested")
    return {"status": "ok", "ts": str(time.time())}
