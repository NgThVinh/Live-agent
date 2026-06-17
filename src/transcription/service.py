"""STT (Speech-to-Text) service abstraction.

The pipeline sees a `SttService` protocol. Implementations:
  * `MockSttService` — returns canned clinical transcripts at a steady cadence
                       (used by the POC, the demo script, and most tests)
  * `NoopSttService` — drops audio chunks on the floor (load tests only)
  * (future) Deepgram / Whisper streaming implementations
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from src.schemas.audio import AudioChunk
from src.schemas.transcript import TranscriptSegment


@runtime_checkable
class SttService(Protocol):
    """Accept a stream of audio chunks; yield transcript segments.

    The protocol is intentionally narrow — we only need the pipeline-level
    shape. The mock can decide its own timing and content.
    """

    def transcribe(
        self,
        session_id: str,
        chunks: AsyncIterator[AudioChunk],
    ) -> AsyncIterator[TranscriptSegment]: ...


class NoopSttService:
    """Drops everything. Useful for load tests that don't care about text."""

    async def transcribe(  # type: ignore[override]
        self,
        session_id: str,
        chunks: AsyncIterator[AudioChunk],
    ) -> AsyncIterator[TranscriptSegment]:
        async for _chunk in chunks:
            if False:
                yield  # pragma: no cover  (make it an async generator)
        return
        yield  # unreachable; keeps the type checker happy  # noqa: B027
