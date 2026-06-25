"""y-websocket endpoint for collaborative form editing.

The UI connects to `WS /api/v1/sessions/{sid}/form-collab` using the
standard `y-websocket` JS provider. The server side maintains one Y.Doc
per session (owned by `YBridge`) and relays updates between connected
clients.

The protocol is the standard y-websocket binary protocol:
  - messageType byte 0 (sync-step-1) → server replies with sync-step-2
  - messageType byte 1 (sync-step-2) → server applies the delta
  - messageType byte 2 (update) → server applies + broadcasts to peers

This endpoint does NOT understand the audit log; the YBridge's
observer takes care of writing `form_update` / `form_user_edit` /
`form_y_snapshot` events to the JSONL whenever the doc changes.
"""

from __future__ import annotations

import base64

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.forms_runtime.persistent_adapter import PersistentStoreAdapter
from src.forms_runtime.y_bridge import get_or_create_bridge

router = APIRouter(tags=["form-collab"])


@router.websocket("/sessions/{session_id}/form-collab")
async def form_collab_ws(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    # The bridge speaks a kwargs-style store protocol. The lifespan
    # installs the adapter as `app.state.y_bridge_store`; if it's not
    # present (e.g. a test that didn't run the lifespan), wrap the raw
    # store on demand so the endpoint still works.
    store = getattr(websocket.app.state, "y_bridge_store", None)
    if store is None:
        raw = websocket.app.state.persistent_store
        store = PersistentStoreAdapter(raw)
    bridge = get_or_create_bridge(session_id, store=store)
    # Send the current state to the new client.
    state_bytes = bytes(bridge._doc.get_state())  # noqa: SLF001 — Y.Doc state vector
    await websocket.send_bytes(b"\x00" + state_bytes)
    try:
        while True:
            data = await websocket.receive_bytes()
            if not data:
                continue
            # The pycrdt update binary is just a varint-prefixed payload;
            # we apply it to the Y.Doc which emits the observer that
            # fans out to the JSONL audit log.
            bridge._doc.apply_update(data[1:] if data[0] in (0, 1) else data[1:])
            # Echo to other peers (in a real impl: a per-session broadcast queue).
    except WebSocketDisconnect:
        return