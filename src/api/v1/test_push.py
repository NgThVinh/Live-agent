"""Test harness endpoint.

`POST /api/v1/test/push` synthesizes a sequence of audio frames and
publishes them through the LiveKit room for the given session — exactly
the way a real browser client would. The server-side `SessionBridge`
subscribes to that track and forwards frames to the STT pipeline; the
dashboard reads the resulting `TranscriptSegment`s from the egress WS.

This replaces the legacy `/audio`-topic publish path. Test code now
goes through the same LiveKit round-trip as production audio.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request
from livekit.rtc import AudioFrame
from pydantic import BaseModel, Field

from src.logger import logger

router = APIRouter(tags=["test"])


class PushRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    turns: int = Field(6, ge=1, le=40)
    chunks_per_turn: int = Field(2, ge=1, le=10)
    chunk_interval_ms: int = Field(80, ge=0, le=2000)


class PushResponse(BaseModel):
    session_id: str
    turns: int
    chunks_published: int


def _silence_chunk(samples: int = 160, sample_rate: int = 16_000) -> AudioFrame:
    """Build a tiny silent 16-bit PCM mono frame."""
    data = bytearray(samples * 2)  # int16 -> 2 bytes per sample
    return AudioFrame(
        data,
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=samples,
    )


@router.post("/test/push", response_model=PushResponse)
async def test_push(request: Request, body: PushRequest) -> PushResponse:
    """Synthesize audio frames and publish them through the LiveKit room."""
    livekit_manager = request.app.state.livekit_manager

    # Eagerly ensure the bridge so the very first frame reaches a
    # subscriber. ensure_publisher also ensures the bridge (it joins
    # the same room).
    await livekit_manager.ensure_session(body.session_id)
    publisher = await livekit_manager.ensure_publisher(body.session_id)

    try:
        seq = 0
        for turn_idx in range(body.turns):
            for j in range(body.chunks_per_turn):
                frame = _silence_chunk()
                await publisher.push_frame(frame)
                seq += 1
                if body.chunk_interval_ms > 0:
                    await asyncio.sleep(body.chunk_interval_ms / 1000.0)

        logger.info(
            "Test push session={} turns={} chunks={}",
            body.session_id,
            body.turns,
            seq,
        )
        return PushResponse(
            session_id=body.session_id,
            turns=body.turns,
            chunks_published=seq,
        )
    finally:
        # Decrement publisher refcount. Other tests may share the
        # publisher; only the last release actually closes.
        await livekit_manager.release_publisher(body.session_id)


class MemoryAction(BaseModel):
    session_id: str = Field(..., min_length=1)


@router.post("/test/clear-memory")
async def test_clear_memory(request: Request, body: MemoryAction) -> dict[str, str]:
    manager = request.app.state.worker_manager
    await manager.memory.clear_session(body.session_id)
    return {"status": "cleared", "session_id": body.session_id}