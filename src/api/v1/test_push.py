"""Test harness endpoint.

`POST /api/v1/test/push` synthesizes a sequence of `AudioChunk`s and
publishes them to `audio_stream.<session_id>` exactly the way the
ingress WebSocket would. This lets the dashboard drive the pipeline
end-to-end with one click, without the UI having to construct binary
chunks itself.
"""

from __future__ import annotations

import asyncio
import base64
import random

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from src.logger import logger
from src.pubsub import topic_audio
from src.schemas.audio import AudioChunk

router = APIRouter(tags=["test"])


class PushRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    turns: int = Field(6, ge=1, le=40)
    chunks_per_turn: int = Field(2, ge=1, le=10)
    chunk_interval_ms: int = Field(80, ge=0, le=2000)
    speaker_pattern: str = Field("alternating", pattern="^(alternating|agent|patient)$")


class PushResponse(BaseModel):
    session_id: str
    turns: int
    chunks_published: int


def _speaker_for(turn_idx: int, pattern: str) -> str:
    if pattern == "agent":
        return "agent"
    if pattern == "patient":
        return "patient"
    return "agent" if turn_idx % 2 == 0 else "patient"


@router.post("/test/push", response_model=PushResponse)
async def test_push(request: Request, body: PushRequest) -> PushResponse:
    manager = request.app.state.worker_manager
    broker = manager.broker
    memory = manager.memory

    # Lazily start the per-session STT worker the way the real ingress does.
    manager.ensure_stt_for(body.session_id)
    # Wait until the worker has subscribed, otherwise the first chunk is lost.
    worker = manager._stt_workers[body.session_id]  # noqa: SLF001
    await worker.wait_ready()

    seq = 0
    for turn_idx in range(body.turns):
        speaker = _speaker_for(turn_idx, body.speaker_pattern)
        for j in range(body.chunks_per_turn):
            is_final = j == body.chunks_per_turn - 1
            raw = bytes(random.getrandbits(8) for _ in range(320))
            chunk = AudioChunk(
                session_id=body.session_id,
                speaker=speaker,  # type: ignore[arg-type]
                seq=seq,
                audio_b64=base64.b64encode(raw).decode("ascii"),
                sample_rate=16000,
                is_final=is_final,
            )
            await broker.publish(topic_audio(body.session_id), chunk)
            seq += 1
            if body.chunk_interval_ms > 0 and not (is_final and j == body.chunks_per_turn - 1 and turn_idx == body.turns - 1):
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


class MemoryAction(BaseModel):
    session_id: str = Field(..., min_length=1)


@router.post("/test/clear-memory")
async def test_clear_memory(request: Request, body: MemoryAction) -> dict[str, str]:
    manager = request.app.state.worker_manager
    await manager.memory.clear_session(body.session_id)
    return {"status": "cleared", "session_id": body.session_id}


class SetPractitionerAction(BaseModel):
    session_id: str = Field(..., min_length=1)
    speaker: str | None = Field(
        None,
        description=(
            "Raw diarization label that the live agent speaks as. Pass null "
            "to clear the override and fall back to the heuristic."
        ),
    )


@router.post("/test/set-speaker")
async def test_set_practitioner(
    request: Request, body: SetPractitionerAction
) -> dict[str, str]:
    """Tell the role mapper which speaker label belongs to the practitioner.

    In a real clinic, the doctor opens the UI and clicks 'I am SPEAKER_00'
    (or the system infers it from 'Hello, I'm Dr. X'). For the POC this
    endpoint exists so the dashboard can drive the same flow.
    """
    role_mapper = request.app.state.role_mapper
    if body.speaker:
        role_mapper.set_practitioner_label(body.session_id, body.speaker)
        msg = f"Set practitioner label for {body.session_id} -> {body.speaker!r}"
    else:
        role_mapper.clear_practitioner_label(body.session_id)
        msg = f"Cleared practitioner override for {body.session_id}"
    logger.info(msg)
    return {"status": "ok", "message": msg}
