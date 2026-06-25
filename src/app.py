"""FastAPI app factory. Wires the worker manager into app.state and
mounts the v1 routes. Lifespan starts/stops the worker fleet.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.api.v1.agent_sse import router as agent_sse_router
from src.api.v1.egress import router as egress_router
from src.api.v1.form_collab_ws import router as form_collab_ws_router
from src.api.v1.forms import router as forms_router
from src.api.v1.history import router as history_router
from src.api.v1.livekit_token import router as livekit_token_router
from src.api.v1.routes import router as v1_router
from src.api.v1.sessions import router as sessions_router
from src.api.v1.status import router as status_router
from src.api.v1.stt_buffer import router as stt_buffer_router
from src.api.v1.test_push import router as test_router
from src.api.v1.test_upload import router as upload_router
from src.api.v1.transcripts_ws import router as transcripts_ws_router
from src.config import settings
from src.livekit.room_manager import LiveKitRoomManager
from src.logger import logger
from src.memory import MemoryStore
from src.persistence import JSONLStore
from src.pubsub import build_broker
from src.workers import WorkerManager

_STATIC_DIR = Path(__file__).resolve().parent / "ui" / "dist"
_INDEX_HTML = _STATIC_DIR / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start the broker + worker fleet + LiveKit room manager, register them on app.state."""
    logger.info("Booting {} v{}", settings.app.PROJECT_NAME, settings.app.VERSION)

    # Own the aiohttp.ClientSession that livekit-plugins (Deepgram, etc.)
    # would otherwise try to pull from `livekit.agents.utils.http_context`.
    # That helper only works inside the worker job context, which we don't
    # run — we drive STT.stream() from FastAPI. Per the plugin docs, the
    # supported escape hatch is to pass our own session at plugin
    # construction time. We open it here and close it on shutdown so the
    # connector pool is reused across every bridge's stream lifetime.
    import aiohttp

    http_session = aiohttp.ClientSession()

    broker = build_broker()
    memory = MemoryStore()
    persistent = JSONLStore(
        dir=Path(settings.persistent.DIR),
        queue_capacity=settings.persistent.QUEUE_CAPACITY,
        batch_size=settings.persistent.BATCH_SIZE,
        batch_interval_ms=settings.persistent.BATCH_INTERVAL_MS,
    )
    # If create_app was passed an override broker / persistent_store,
    # use those instead of building fresh ones.
    if hasattr(app.state, "broker"):
        broker = app.state.broker
    if hasattr(app.state, "persistent_store"):
        persistent = app.state.persistent_store

    # Per-session Y.Doc bridge registry. Built BEFORE WorkerManager
    # so the form-extraction worker can be wired with a factory that
    # produces the SAME bridge the y-websocket endpoint subscribes
    # to — otherwise worker writes land on a different Y.Doc than
    # the one the FORM tab observes (the bug that broke live updates).
    from src.agents.agui_event_bus import AGUIEventBus
    from src.agents.agui_events import FormConflictEvent
    from src.forms_runtime.conflict import ConflictDetector, ConflictInfo
    from src.forms_runtime.persistent_adapter import PersistentStoreAdapter
    from src.forms_runtime.y_bridge import (
        YBridge,
        cold_start_from_jsonl,
        drop_bridge,
        get_or_create_bridge,
    )

    _y_bridge_store = PersistentStoreAdapter(persistent)
    app.state.y_bridges: dict[str, YBridge] = {}
    app.state.y_bridge_store = _y_bridge_store
    _jsonl_dir = Path(settings.persistent.DIR)

    def _make_conflict_callback(session_id: str):
        """Capture the session_id in a closure so the bridge can
        reach its AG-UI bus lazily (the bus may not exist yet at
        bridge construction time)."""
        manager_ref = app.state.worker_manager

        def _on_conflict(info: ConflictInfo) -> None:
            bus = manager_ref._buses.get(session_id)  # type: ignore[attr-defined]
            if not isinstance(bus, AGUIEventBus):
                return
            bus.on_form_conflict(
                FormConflictEvent(
                    field=info.field,
                    value_user=info.user_value,
                    value_agent=info.agent_value,
                    ts_user=info.user_ts,
                    ts_agent=info.agent_ts,
                )
            )

        return _on_conflict

    def _get_or_create_y_bridge(sid: str) -> YBridge:
        # Fast path: the bridge is already live in this process.
        # Covers every WS reconnect within a single backend lifetime —
        # the in-memory doc has the latest form state, no replay
        # needed.
        bridge = app.state.y_bridges.get(sid)
        if bridge is not None:
            return bridge
        # Cold-start path: a fresh bridge for a session we have
        # never seen in this process (typically: the backend was
        # restarted since the session last wrote). The form data IS
        # in the JSONL audit log (the worker's `bridge.agent_update`
        # enqueues it via `PersistentStoreAdapter`) — we just need
        # to replay it into the new in-memory Y.Doc so the FORM tab
        # shows the persisted fields on first connect. Without this,
        # a backend restart would surface as "all my fields
        # disappeared" even though no data was actually lost.
        detector = ConflictDetector()
        new_bridge = cold_start_from_jsonl(
            sid,
            store=_y_bridge_store,  # type: ignore[arg-type]
            jsonl_dir=_jsonl_dir,
            snapshot_every=settings.y_bridge.SNAPSHOT_EVERY,
            conflict_detector=detector,
            on_conflict=_make_conflict_callback(sid),
        )
        # Race-safe publish: if a concurrent caller already inserted
        # a bridge for this session_id (two WS connects at once),
        # use theirs and discard ours. The discarded bridge never
        # received any traffic, so dropping it is safe.
        return app.state.y_bridges.setdefault(sid, new_bridge)

    def _drop_y_bridge(sid: str) -> None:
        drop_bridge(sid, bridges=app.state.y_bridges)

    app.state.get_y_bridge = _get_or_create_y_bridge
    app.state.drop_y_bridge = _drop_y_bridge

    manager = WorkerManager(
        broker=broker,
        memory=memory,
        form_extraction_settings=settings.form_extraction,
        persistent_store=persistent,
        y_bridge_factory=app.state.get_y_bridge,
    )

    await persistent.start()
    await manager.start()

    # LiveKit-side wiring. Each per-session bridge is created on
    # demand by the egress WS / token / test endpoints via
    # `LiveKitRoomManager.ensure_session()`. Raw diarization labels are
    # surfaced as-is on TranscriptSegment.speaker; a role mapper will be
    # reintroduced later.
    livekit_manager = LiveKitRoomManager(
        url=settings.livekit.URL,
        api_key=settings.livekit.API_KEY,
        api_secret=settings.livekit.API_SECRET,
        broker=broker,
        http_session=http_session,
        form_extraction_worker=manager.form_extraction,
        persistent_store=persistent,
    )

    app.state.worker_manager = manager
    if not hasattr(app.state, "broker"):
        app.state.broker = broker
    app.state.memory = memory
    if not hasattr(app.state, "persistent_store"):
        app.state.persistent_store = persistent
    app.state.form_extraction = manager.form_extraction
    app.state.livekit_manager = livekit_manager
    app.state.http_session = http_session
    # Only set the default persistent_dir if create_app didn't override it.
    if not hasattr(app.state, "persistent_dir"):
        app.state.persistent_dir = Path(settings.persistent.DIR)
    if not hasattr(app.state, "sessions_dir"):
        app.state.sessions_dir = Path(settings.persistent.DIR).parent / "sessions"

    # Load the YAML form catalog at boot. Missing dir → empty catalog;
    # malformed YAML → app fails to start (loud failure beats silent
    # miscompile). The catalog is read by session init for validation
    # and by FormExtractionWorker for the active spec.
    from src.forms_runtime.loader import discover_and_load
    from src.forms_runtime.registry import set_catalog

    # Default to the project-shipped `forms/` directory (next to the
    # clinical-scribe package). Production deployments can override
    # via `FORMS_DIR` env or `create_app(forms_dir=...)`. Order of
    # precedence (highest first): `create_app(forms_dir=...)` kwarg →
    # `FORMS_DIR` env → bundled default.
    _project_root = Path(__file__).resolve().parent.parent
    if getattr(app.state, "forms_dir", None) is not None:
        forms_dir = Path(app.state.forms_dir)
    else:
        env_forms_dir = os.getenv("FORMS_DIR")
        forms_dir = Path(env_forms_dir) if env_forms_dir else _project_root / "forms"
    catalog = discover_and_load(forms_dir)
    set_catalog(catalog)
    app.state.forms_catalog = catalog
    app.state.forms_dir = forms_dir
    logger.info("Loaded {} form(s) from {}", len(catalog), forms_dir)

    logger.info(
        "Ready. broker={} livekit_url={}",
        type(broker).__name__,
        settings.livekit.URL,
    )
    try:
        yield
    finally:
        logger.info("Shutting down")
        await livekit_manager.aclose()
        # On shutdown:
        worker_manager = app.state.worker_manager
        for sid in list(worker_manager._buses):  # type: ignore[attr-defined]
            await worker_manager.shutdown_bus(sid)
        # Drop any Y-bridges we created — they hold Y.Doc state in
        # memory and would otherwise leak across process restarts.
        for sid in list(getattr(app.state, "y_bridges", {})):
            drop_bridge(sid, bridges=app.state.y_bridges)
        await manager.stop()
        await persistent.stop()
        await http_session.close()


def create_app(
    sessions_dir: Path | None = None,
    persistent_dir: Path | None = None,
    forms_dir: Path | None = None,
    broker: object | None = None,
    persistent_store: object | None = None,
) -> FastAPI:
    app = FastAPI(
        title=settings.app.PROJECT_NAME,
        version=settings.app.VERSION,
        debug=settings.app.DEBUG,
        lifespan=lifespan,
    )
    # CORS — wide open in dev so the Vite dev server (:5173) and any
    # remote baseUrl override can POST to the API. The browser sends
    # an OPTIONS preflight for `Content-Type: application/json`; without
    # this middleware every preflight returns 405. Tighten before any
    # non-local deployment (the platform's deployment config will own
    # the allow-list there).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if sessions_dir is not None:
        app.state.sessions_dir = sessions_dir
    if persistent_dir is not None:
        app.state.persistent_dir = persistent_dir
    if forms_dir is not None:
        app.state.forms_dir = forms_dir
    if broker is not None:
        app.state.broker = broker
    if persistent_store is not None:
        app.state.persistent_store = persistent_store
    _register_routes(app)
    return app


def _register_routes(app: FastAPI) -> None:
    # Register the sessions router first so its `GET /sessions` handler
    # takes precedence over the legacy `GET /sessions` in `v1_router`
    # (which exposes in-memory store keys and is not session-aware).
    app.include_router(sessions_router, prefix="/api/v1")
    app.include_router(forms_router, prefix="/api/v1")
    app.include_router(v1_router, prefix="/api/v1")
    app.include_router(egress_router, prefix="/api/v1")
    app.include_router(status_router, prefix="/api/v1")
    app.include_router(test_router, prefix="/api/v1")
    app.include_router(upload_router, prefix="/api/v1")
    app.include_router(livekit_token_router, prefix="/api/v1")
    app.include_router(history_router, prefix="/api/v1")
    app.include_router(agent_sse_router, prefix="/api/v1")
    app.include_router(transcripts_ws_router, prefix="/api/v1")
    app.include_router(form_collab_ws_router, prefix="/api/v1")
    app.include_router(stt_buffer_router, prefix="/api/v1")

    if _STATIC_DIR.exists():
        # Serve the operator console. We mount as a StaticFiles app for
        # any /ui/* request, and also redirect `/` → `/ui/` for convenience.
        app.mount(
            "/ui",
            StaticFiles(directory=str(_STATIC_DIR), html=True),
            name="ui",
        )

        @app.get("/", include_in_schema=False)
        async def _root() -> RedirectResponse:
            return RedirectResponse(url="/ui/")

        @app.get("/ui/", include_in_schema=False)
        async def _ui_index() -> FileResponse:
            return FileResponse(str(_INDEX_HTML))