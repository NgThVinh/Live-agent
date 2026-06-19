"""Audio ingress WebSocket.

The client (PBX, browser, mock-audio CLI) opens a WebSocket to
`/api/v1/sessions/{session_id}/audio` and sends `AudioChunk` JSON
messages. We validate, lazily start a per-session STT worker, and
publish each chunk to `audio_stream.<session_id>`. We ack each chunk
back to the sender so they can flow-control.

This endpoint is intentionally thin — it must not block on LLM calls.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status

from src.logger import logger
from src.pubsub import topic_audio
from src.schemas.audio import AudioAck, AudioChunk

router = APIRouter(tags=["ingress"])


@router.websocket("/sessions/{session_id}/audio")
async def audio_ingress(websocket: WebSocket, session_id: str) -> None:
    manager = websocket.app.state.worker_manager
    broker = manager.broker
    memory = manager.memory

    await websocket.accept()
    logger.info("Ingress opened session={} client={}", session_id, websocket.client)
    manager.attach_ingest_client(session_id)

    # Lazily start the per-session STT worker the first time we see audio.
    # `ensure_stt_for` is async and internally awaits the worker's
    # `wait_ready` event so the first published chunk cannot be lost.
    await manager.ensure_stt_for(session_id)
    await memory.clear_session(session_id)  # fresh start
    manager.clear_session_telemetry(session_id)

    try:
        while True:
            raw = await websocket.receive_json()
            try:
                chunk = AudioChunk.model_validate(raw)
            except Exception as e:
                manager.bump_audio_chunks(session_id, invalid=True)
                await websocket.send_json(
                    {"error": "invalid_chunk", "detail": str(e), "session_id": session_id}
                )
                continue

            if chunk.session_id != session_id:
                manager.bump_audio_chunks(session_id, invalid=True)
                await websocket.send_json(
                    {
                        "error": "session_mismatch",
                        "expected": session_id,
                        "got": chunk.session_id,
                    }
                )
                continue

            # Auto-restart: if the per-session STT worker died (e.g. the
            # upstream Deepgram WS timed out), spin up a fresh one before
            # publishing this chunk. `ensure_stt_for` is cheap when the
            # worker is alive (one dict lookup + an `is_done()` check);
            # on death it fully re-spawns the task and awaits ready.
            await manager.ensure_stt_for(session_id)
            manager.bump_audio_chunks(session_id)
            await broker.publish(topic_audio(session_id), chunk)
            await websocket.send_json(
                AudioAck(session_id=session_id, seq=chunk.seq, accepted=True).model_dump()
            )
    except WebSocketDisconnect:
        logger.info("Ingress closed session={}", session_id)
    except Exception:
        logger.exception("Ingress crashed session={}", session_id)
        try:
            await websocket.close(code=status.WS_1011_INTERNAL_ERROR)
        except RuntimeError:
            pass
    finally:
        manager.detach_ingest_client(session_id)
