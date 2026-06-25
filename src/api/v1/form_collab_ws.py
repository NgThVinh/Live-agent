"""y-websocket endpoint for collaborative form editing.

The UI connects to `WS /api/v1/sessions/{sid}/form-collab` using the
standard `y-websocket` JS provider. The server side maintains one Y.Doc
per session (owned by `YBridge`) and relays updates between connected
clients.

The protocol is the standard y-websocket binary protocol:
  - messageType byte 0 (sync-step-1) → server replies with sync-step-2
  - messageType byte 1 (sync-step-2) → server applies the delta
  - messageType byte 2 (update) → server applies + broadcasts to peers

The YBridge's doc observer fans out every change to the registered
WebSocket subscribers. Inbound client writes are applied via
`apply_external_update(update, skip=this_socket)` so the change is
echoed to OTHER clients only — never back to its source (that would
loop). The observer also covers extraction-worker writes via
`bridge.agent_update(...)`, which is why opening the FORM tab while
transcription is running shows fields appearing live.

The fan-out is delivered through a per-socket `asyncio.Queue` and
a small background task. We CANNOT call `send_bytes` directly from
the pycrdt observer — it runs synchronously inside `apply_update`
on the asyncio thread, so awaiting would block the loop and
`create_task` against a different loop would never deliver.

This endpoint does NOT understand the audit log; the YBridge's
observer takes care of writing `form_update` / `form_user_edit` /
`form_y_snapshot` events to the JSONL whenever the doc changes.
"""

from __future__ import annotations

import asyncio
import base64
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.forms_runtime.persistent_adapter import PersistentStoreAdapter
from src.forms_runtime.y_bridge import get_or_create_bridge

logger = logging.getLogger(__name__)

router = APIRouter(tags=["form-collab"])


@router.websocket("/sessions/{session_id}/form-collab")
async def form_collab_ws(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    # Use the lifespan-installed factory if present. The factory
    # cold-starts the bridge from the JSONL audit log when the
    # session has never been seen in this process (typical: the
    # backend was restarted since the session last wrote). Without
    # this, the FORM tab would render empty fields after a backend
    # restart even though the data IS on disk.
    factory = getattr(websocket.app.state, "get_y_bridge", None)
    if factory is not None:
        bridge = factory(session_id)
    else:
        # No lifespan-installed factory (e.g. a test that wired
        # the registry directly). Fall back to the simple
        # get-or-create helper so the endpoint still works in
        # that mode.
        store = getattr(websocket.app.state, "y_bridge_store", None)
        if store is None:
            raw = websocket.app.state.persistent_store
            store = PersistentStoreAdapter(raw)
        bridges = getattr(websocket.app.state, "y_bridges", None)
        bridge = get_or_create_bridge(session_id, store=store, bridges=bridges)

    # Per-socket fan-out queue. The pycrdt observer fires
    # synchronously inside `apply_update` and is forbidden from
    # awaiting the WS send; we drop deltas into this queue and let
    # `_pump_fanout` drain them on the asyncio loop. A bounded
    # queue (maxsize=64) means a slow client cannot let the bridge
    # observer block forever — overflowing drops are logged.
    fanout_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=64)

    def _enqueue(delta: bytes) -> None:
        # This runs synchronously inside the pycrdt observer on the
        # asyncio thread. `put_nowait` does not yield to the loop,
        # which is the whole point — we don't want to await here.
        try:
            fanout_queue.put_nowait(delta)
        except asyncio.QueueFull:
            logger.warning(
                "fan-out queue full for session=%s; dropping delta",
                session_id,
            )

    async def _pump_fanout() -> None:
        try:
            while True:
                delta = await fanout_queue.get()
                await websocket.send_bytes(b"\x00" + delta)
        except WebSocketDisconnect:
            return
        except Exception:  # noqa: BLE001
            logger.debug(
                "fan-out pump exiting session=%s",
                session_id, exc_info=True,
            )

    pump_task = asyncio.create_task(_pump_fanout())
    bridge.subscribe(websocket, _enqueue)
    try:
        # Send the current state to the new client. We send this
        # BEFORE entering the receive loop so the UI can render the
        # current form state on (re)connect. NOTE: this initial send is
        # NOT routed through the observer — it's a one-shot sync frame
        # containing the FULL doc state, not a delta.
        #
        # This must be `bridge.get_state_bytes()` (full Y.Doc state),
        # NOT `bridge._doc.get_state()` (state vector — a tiny
        # version-marker blob). A y-websocket client that receives the
        # state vector as an "update" ends up with an empty local
        # Y.Doc and the FORM tab renders blank fields. The same bug
        # used to apply on every reconnect — leaving and returning to
        # the FORM tab closed the WS, the new WS reopened and got the
        # state vector, and the persisted fields were invisible until
        # the worker wrote a new delta.
        await websocket.send_bytes(b"\x00" + bridge.get_state_bytes())
        while True:
            data = await websocket.receive_bytes()
            if not data:
                continue
            # The pycrdt update binary is just a varint-prefixed payload;
            # we apply it to the Y.Doc which emits the observer that
            # fans out to the JSONL audit log AND to other WebSocket
            # clients. The `skip=websocket` argument tells the
            # bridge's observer NOT to echo this delta back to us
            # (it would loop indefinitely otherwise).
            bridge.apply_external_update(bytes(data[1:]), skip=websocket)
    except WebSocketDisconnect:
        return
    finally:
        bridge.unsubscribe(websocket)
        pump_task.cancel()
        try:
            await pump_task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
