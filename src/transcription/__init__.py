"""STT factory + re-exports."""

from __future__ import annotations

from src.config import settings
from src.transcription.mock_stt import MockSttService
from src.transcription.service import NoopSttService, SttService


def build_stt_service() -> SttService:
    """Build the STT service selected by config."""
    backend = settings.stt.BACKEND.lower().strip()
    if backend == "mock":
        return MockSttService(chunk_duration_ms=settings.stt.CHUNK_DURATION_MS)
    if backend == "noop":
        return NoopSttService()
    raise ValueError(
        f"Unknown STT_BACKEND={backend!r}. Expected 'mock' or 'noop'."
    )


__all__ = ["SttService", "MockSttService", "NoopSttService", "build_stt_service"]
