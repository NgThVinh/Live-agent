"""Insights egress WebSocket.

The dashboard connects to `/api/v1/sessions/{session_id}/insights` and
receives:
  * `TranscriptSegment` messages (live captions — both partial and final)
  * `CopilotInsight` messages (UI cards to render)
  * `FormUpdate` messages (incremental Outpatient Examination Form patches
    emitted by the FormExtractionWorker)

We fan-in by subscribing to `transcript.*`, `insight.*` and
`form_update.*` on the same socket. The streams are merged by the
broker (in-order delivery per topic, no cross-topic ordering
guarantees — that's the dashboard's problem to handle).
"""

from __future__ import annotations

import asyncio
import contextlib

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.logger import logger
from src.pubsub import topic_form_update, topic_insight, topic_transcript
from src.schemas.form_update import FormUpdate
from src.schemas.insights import CopilotInsight
from src.schemas.transcript import TranscriptSegment

router = APIRouter(tags=["egress"])


def _coerce(msg: object) -> object:
    """RedisBroker rehydration — rehydrate based on field shape."""
    if not isinstance(msg, dict):
        return msg
    if "type" in msg and "title" in msg and "body" in msg:
        return CopilotInsight.model_validate(msg)
    if "speaker" in msg and "text" in msg and "kind" in msg:
        return TranscriptSegment.model_validate(msg)
    if "fields" in msg and "session_id" in msg:
        return FormUpdate.model_validate(msg)
    return msg


async def _drain(subscription, sink: asyncio.Queue, label: str) -> None:
    try:
        async with subscription as sub:
            while True:
                msg = await sub.get()
                msg = _coerce(msg)
                await sink.put((label, msg))
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Egress drain crashed for {}", label)


@router.websocket("/sessions/{session_id}/insights")
async def insight_egress(websocket: WebSocket, session_id: str) -> None:
    manager = websocket.app.state.worker_manager
    broker = manager.broker
    livekit_manager = websocket.app.state.livekit_manager

    await websocket.accept()
    logger.info("Egress opened session={} client={}", session_id, websocket.client)

    # Ensure the LiveKit room is alive and we're subscribed to its
    # audio. The bridge closes only when the last WS releases.
    await livekit_manager.ensure_session(session_id)

    queue: asyncio.Queue[tuple[str, object]] = asyncio.Queue()
    transcript_sub = broker.subscribe(topic_transcript(session_id))
    insight_sub = broker.subscribe(topic_insight(session_id))
    form_sub = broker.subscribe(topic_form_update(session_id))

    t_task = asyncio.create_task(_drain(transcript_sub, queue, "transcript"))
    i_task = asyncio.create_task(_drain(insight_sub, queue, "insight"))
    f_task = asyncio.create_task(_drain(form_sub, queue, "form_update"))

    # Block until every drain task has actually registered its
    # subscription on the broker. Otherwise the first published
    # transcript/insight/form_update can land before the subs exist and
    # be lost.
    await transcript_sub.ready.wait()
    await insight_sub.ready.wait()
    await form_sub.ready.wait()

    async def sender() -> None:
        while True:
            label, msg = await queue.get()
            try:
                # `mode="json"` serializes datetimes as ISO strings so
                # Starlette's send_json doesn't choke on them.
                payload = (
                    msg.model_dump(mode="json")
                    if hasattr(msg, "model_dump")
                    else msg
                )
                await websocket.send_json({"stream": label, "payload": payload})
                logger.debug("Egress sent stream={} type={}", label, type(msg).__name__)
            except WebSocketDisconnect:
                # Client went away mid-send. Stop the sender — the watcher
                # will see the same disconnect and tear the egress down.
                logger.info("Egress sender saw disconnect, stopping session={}", session_id)
                return
            except Exception:
                # DO NOT break the sender on a single bad message — that
                # would silently drop every subsequent transcript /
                # insight / form_update for the rest of the session,
                # making it look like "transcripts stopped" after the
                # first error. Log loudly and keep pumping.
                logger.exception(
                    "Egress send failed for stream={} type={} — dropping this message, continuing",
                    label, type(msg).__name__,
                )
                await asyncio.sleep(0)  # yield so we don't busy-loop on a poison message

    sender_task = asyncio.create_task(sender(), name=f"egress-send:{session_id}")

    # Run the drain tasks and the sender concurrently with a watcher that
    # detects client disconnects. We deliberately avoid a blocking
    # `await websocket.receive_text()` in this coroutine because it can
    # serialize with the sender task on the WebSocket's internal lock.
    async def watcher() -> None:
        try:
            # We don't expect inbound messages, but receive() lets us
            # detect disconnects promptly. Wrap in wait_for so a stuck
            # client doesn't block shutdown.
            while True:
                try:
                    msg = await asyncio.wait_for(websocket.receive(), timeout=60.0)
                    # Client sent us something — almost certainly a
                    # websocket.disconnect frame, since the dashboard
                    # never sends text. The disconnect is signalled by
                    # `_raise_on_disconnect` only in receive_text/json;
                    # raw `receive()` returns the frame and we treat
                    # any client→server message as a disconnect hint.
                    if msg.get("type") == "websocket.disconnect":
                        logger.info(
                            "Egress watcher saw disconnect session={} code={}",
                            session_id, msg.get("code"),
                        )
                        return
                except asyncio.TimeoutError:
                    continue
        except WebSocketDisconnect:
            logger.info("Egress watcher saw disconnect session={}", session_id)
        except RuntimeError as e:
            # Starlette raises RuntimeError("Cannot call 'receive' once a
            # disconnect message has been received.") if a concurrent
            # sender races ahead of us and consumes the disconnect frame
            # first. Treat as a normal disconnect.
            if "disconnect" in str(e).lower():
                logger.info("Egress watcher saw late disconnect session={}", session_id)
            else:
                logger.exception("Egress watcher crashed session={}", session_id)
        except Exception:
            logger.exception("Egress watcher crashed session={}", session_id)

    watcher_task = asyncio.create_task(watcher(), name=f"egress-watch:{session_id}")

    # Wait for the watcher to finish (client disconnected) or the sender
    # to finish (send error). Whichever happens first, tear down.
    done, pending = await asyncio.wait(
        {watcher_task, sender_task},
        return_when=asyncio.FIRST_COMPLETED,
    )
    logger.info("Egress tearing down session={} done={}", session_id, [t.get_name() for t in done])

    for t in (t_task, i_task, f_task, sender_task, watcher_task):
        t.cancel()
    for t in (t_task, i_task, f_task, sender_task, watcher_task):
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await t

    # Release the LiveKit bridge refcount. If this was the last
    # participant, the bridge disconnects from the room.
    with contextlib.suppress(Exception):
        await livekit_manager.release_session(session_id)

    with contextlib.suppress(Exception):
        await websocket.close()