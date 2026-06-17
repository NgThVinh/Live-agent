"""Entry points. `uv run clinical-scribe` starts the API.
`uv run clinical-scribe-worker` is a stub for running workers as a
standalone process (placeholder for the scale-out architecture).
"""

from __future__ import annotations

from src.app import create_app

app = create_app()


def run() -> None:
    """`uv run clinical-scribe` — start the FastAPI server."""
    import uvicorn

    from src.config import settings

    uvicorn.run(
        "src.main:app",
        host=settings.app.HOST,
        port=settings.app.PORT,
        reload=settings.app.DEBUG,
        log_level=settings.log.LEVEL.lower(),
    )


def run_worker() -> None:
    """`uv run clinical-scribe-worker` — placeholder.

    In a real deployment we'd split the worker fleet out so they could
    be scaled independently. For the POC the workers run inside the API
    process via the FastAPI lifespan, so this just logs a hint.
    """
    from src.logger import logger

    logger.warning(
        "Standalone worker mode is a stub — for the POC the workers run "
        "inside the API process. See src/workers/manager.py."
    )


if __name__ == "__main__":
    run()
