"""STT partial-transcript inspector endpoint.

GET /api/v1/sessions/{sid}/stt-buffer
    Returns the per-speaker partials the STT pipeline is currently
    streaming for this session. The dashboard's `ProbeInspector`
    polls this every 500ms while the operator is looking at the STT
    stage so the "speaker turn buffer — pending partials" panel can
    render in real time.

Response shape
--------------
Two states:

  * **No live STT** for this session (no bridge registered, or bridge
    closed): `{"exists": false}` — the UI renders "no buffer".
  * **Live STT**: `{"exists": true, "entries": [SttBufferEntry, ...]}`.
    Entries are an arbitrary-order list of partials keyed by speaker;
    the UI sorts/groups as it sees fit.

Why a separate endpoint from the WS egress stream
------------------------------------------------
The egress WS at `/sessions/{sid}/insights` only forwards published
broker messages (final transcripts, copilot insights, form updates).
INTERIM_TRANSCRIPT events are deliberately dropped from the broker
because downstream consumers want stitched finals, not rerunning
partials. The buffer inspector needs exactly those dropped partials
to render its preview cards, so we expose them through a dedicated
HTTP endpoint backed by the adapter's in-memory state instead of
threading them through the broker.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from src.livekit.room_manager import LiveKitRoomManager
from src.transcription.event_adapter import SttBufferEntry

router = APIRouter(tags=["stt-buffer"])


class SttBufferPayload(BaseModel):
    """Wire shape returned to the operator console.

    `exists=False` means there is no live STT bridge for this session
    (no one has joined the LiveKit room yet, or it has been closed).
    The UI treats this as "render an empty card" — distinct from
    `exists=true, entries=[]` which would mean "live STT, but no
    partials in flight right now".

    `entries` is omitted from the JSON when `exists=False` so the
    "no live STT" payload is exactly `{"exists": false}` and the
    "live STT" payload is `{"exists": true, "entries": [...]}`. Two
    states, two shapes — the UI keys off `exists` only.
    """

    exists: bool
    entries: list[SttBufferEntry] | None = Field(default=None)


@router.get(
    "/sessions/{session_id}/stt-buffer",
    response_model=SttBufferPayload,
    response_model_exclude_none=True,
)
def get_stt_buffer(session_id: str, request: Request) -> SttBufferPayload:
    """Read the current per-speaker partials for the session's STT."""
    manager: LiveKitRoomManager | None = getattr(
        request.app.state, "livekit_manager", None,
    )
    if manager is None:
        # Lifespan didn't run (e.g. some test setups). Mirror the
        # "no bridge" path so the UI gets a consistent shape.
        return SttBufferPayload(exists=False, entries=None)

    bridge = manager.get(session_id)
    if bridge is None:
        return SttBufferPayload(exists=False, entries=None)

    raw: list[SttBufferEntry] = bridge.stt_buffer_snapshot()
    return SttBufferPayload(exists=True, entries=raw)
