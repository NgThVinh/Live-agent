"""WebSocket endpoint for the transcript firehose.

Transcripts are continuous deltas, not state — they belong on a
plain WebSocket rather than the AG-UI SSE channel.
"""

from __future__ import annotations

import asyncio
import contextlib

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.logger import logger
from src.pubsub import topic_transcript
from src.schemas.transcript import TranscriptSegment

router = APIRouter(tags=["transcripts"])


@router.websocket("/sessions/{session_id}/transcripts")
async def transcripts_ws(websocket: WebSocket, session_id: str) -> None:
    manager = websocket.app.state.worker_manager
    broker = manager.broker
    await websocket.accept()
    logger.info("transcripts WS opened session={}", session_id)

    sub = broker.subscribe(topic_transcript(session_id))

    async def sender() -> None:
        try:
            async with sub:
                while True:
                    msg = await sub.get()
                    if not isinstance(msg, TranscriptSegment):
                        continue
                    payload = msg.model_dump(mode="json")
                    await websocket.send_json({"stream": "transcript", "payload": payload})
        except WebSocketDisconnect:
            return
        except Exception:
            logger.exception("transcripts sender crashed session={}", session_id)

    sender_task = asyncio.create_task(sender(), name=f"tx-sender:{session_id}")

    async def watcher() -> None:
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(websocket.receive(), timeout=60.0)
                    if msg.get("type") == "websocket.disconnect":
                        return
                except asyncio.TimeoutError:
                    continue
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("transcripts watcher crashed session={}", session_id)

    watcher_task = asyncio.create_task(watcher(), name=f"tx-watch:{session_id}")

    done, _pending = await asyncio.wait(
        {sender_task, watcher_task}, return_when=asyncio.FIRST_COMPLETED,
    )
    for t in (sender_task, watcher_task):
        t.cancel()
    for t in (sender_task, watcher_task):
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await t
    with contextlib.suppress(Exception):
        await websocket.close()
