"""Session history — streams the persistent JSONL audit log for one session.

Read-only. The history endpoint is the only consumer of the
`PersistentStore.read_session` API in the POC; no rehydration into
the hot store happens on read.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from src.persistence.store import PersistentEvent

router = APIRouter(tags=["history"])


@router.get("/sessions/{session_id}/history")
async def session_history(request: Request, session_id: str) -> StreamingResponse:
    persistent = request.app.state.persistent_store

    async def _stream():
        async for ev in persistent.read_session(session_id):
            yield ev.model_dump_json() + "\n"

    return StreamingResponse(_stream(), media_type="application/x-ndjson")
