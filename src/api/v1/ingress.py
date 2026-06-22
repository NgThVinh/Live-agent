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

    # Block on worker startup so the audio subscription is registered
    # BEFORE we start publishing. `SttWorker.run` opens
    # `broker.subscribe(...)` and then `_mark_ready()`; the
    # `ensure_stt_for` coroutine waits on `wait_ready()` and only
    # returns once that subscription is live. If we let the receive
    # loop run before the worker is ready, the first chunks are
    # published into a topic with no subscriber — MemoryBroker has no
    # replay buffer, so those chunks are silently lost, Deepgram
    # never sees them, and (worse) the file is short enough that the
    # 10s net0001 timeout can fire before the next chunk lands.
    #
    # For `MemoryBroker` (POC default) this is effectively instant —
    # `_register` just appends to a list. For `RedisBroker` the
    # `psubscribe` round-trip can take a few hundred ms; that's still
    # acceptable, and there's a separate timeout in the Redis client
    # that surfaces the failure rather than hanging the receive loop.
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
            # upstream Deepgram WS timed out), spin up a fresh one in the
            # background. We do NOT await it here — `ensure_stt_for` can
            # block on the broker subscription for as long as Deepgram's
            # net0001 timeout (10s+), which would stall the receive loop
            # and lose acks. If the new worker isn't ready yet, this
            # chunk is published into the broker without a subscriber;
            # that's an acceptable loss vs. stalling the wire.
            existing = manager._stt_workers.get(session_id)  # noqa: SLF001
            if existing is None or (existing._task is not None and existing._task.done()):  # noqa: SLF001
                logger.info(
                    "Auto-restarting STT worker for session={} (existing={})",
                    session_id,
                    existing is not None,
                )
                asyncio.create_task(manager.ensure_stt_for(session_id))
            manager.bump_audio_chunks(session_id)
            # Publish in the background so a stalled Redis broker cannot
            # block the receive loop. If the publish fails (e.g. broker
            # down for >2s) the chunk is logged and dropped — the user
            # still sees the wire working through the chunk counter and
            # ack, just not the transcript.
            async def _publish_with_timeout() -> None:
                try:
                    await asyncio.wait_for(
                        broker.publish(topic_audio(session_id), chunk),
                        timeout=2.0,
                    )
                except (asyncio.TimeoutError, Exception) as e:  # noqa: BLE001
                    logger.warning(
                        "Ingress publish dropped session={} seq={} err={}",
                        session_id, chunk.seq, e,
                    )

            asyncio.create_task(_publish_with_timeout())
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
