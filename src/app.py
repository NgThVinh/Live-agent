"""FastAPI app factory. Wires the worker manager into app.state and
mounts the v1 routes. Lifespan starts/stops the worker fleet.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.api.v1.egress import router as egress_router
from src.api.v1.ingress import router as ingress_router
from src.api.v1.livekit_token import router as livekit_token_router
from src.api.v1.routes import router as v1_router
from src.api.v1.status import router as status_router
from src.api.v1.test_push import router as test_router
from src.api.v1.test_upload import router as upload_router
from src.config import settings
from src.diarization import build_role_mapper
from src.livekit.room_manager import LiveKitRoomManager
from src.logger import logger
from src.memory import MemoryStore
from src.pubsub import build_broker
from src.transcription import build_stt_service
from src.workers import WorkerManager


_STATIC_DIR = Path(__file__).resolve().parent / "static"
_INDEX_HTML = _STATIC_DIR / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start the broker + worker fleet + LiveKit room manager, register them on app.state."""
    logger.info("Booting {} v{}", settings.app.PROJECT_NAME, settings.app.VERSION)

    broker = build_broker()
    memory = MemoryStore()
    stt = build_stt_service()
    role_mapper = build_role_mapper()
    manager = WorkerManager(
        broker=broker,
        memory=memory,
        stt=stt,
        role_mapper=role_mapper,
        gatekeeper_settings=settings.gatekeeper,
    )

    await manager.start()

    # LiveKit-side wiring. Each per-session bridge is created on
    # demand by the egress WS / test endpoints via
    # `LiveKitRoomManager.ensure_session()`. The role resolver is
    # shared with the legacy `RoleMapper` via the test endpoint's
    # `set-speaker` override so the existing tests keep working.
    from src.transcription.role_resolver import RoleResolver

    role_resolver = RoleResolver()
    livekit_manager = LiveKitRoomManager(
        url=settings.livekit.URL,
        api_key=settings.livekit.API_KEY,
        api_secret=settings.livekit.API_SECRET,
        broker=broker,
        role_resolver=role_resolver,
    )

    app.state.worker_manager = manager
    app.state.broker = broker
    app.state.memory = memory
    app.state.role_mapper = role_mapper
    app.state.livekit_manager = livekit_manager

    logger.info(
        "Ready. broker={} stt={} role_mapper={} livekit_url={}",
        type(broker).__name__,
        type(stt).__name__,
        type(role_mapper).__name__,
        settings.livekit.URL,
    )
    try:
        yield
    finally:
        logger.info("Shutting down")
        await livekit_manager.aclose()
        await manager.stop()


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app.PROJECT_NAME,
        version=settings.app.VERSION,
        debug=settings.app.DEBUG,
        lifespan=lifespan,
    )
    _register_routes(app)
    return app


def _register_routes(app: FastAPI) -> None:
    app.include_router(v1_router, prefix="/api/v1")
    app.include_router(ingress_router, prefix="/api/v1")
    app.include_router(egress_router, prefix="/api/v1")
    app.include_router(status_router, prefix="/api/v1")
    app.include_router(test_router, prefix="/api/v1")
    app.include_router(upload_router, prefix="/api/v1")
    app.include_router(livekit_token_router, prefix="/api/v1")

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
