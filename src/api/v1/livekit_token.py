"""LiveKit JWT issuance for browser clients.

`POST /api/v1/sessions/{session_id}/token` mints a short-lived JWT the
debug UI (or any browser client) uses to join the LiveKit room for the
session as a publisher. The server-side `SessionBridge` is also a
member of the room (as a silent listener), so audio published by the
browser is automatically picked up by the STT pipeline.

Authentication
--------------
The POC accepts any identity (the dashboard is local). The token's
`can_publish=True` so the browser's microphone is forwarded into the
room; `can_subscribe=True` so the browser can also see other
participants' tracks (none today, but the capability is symmetric with
the server-side token).
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from src.config import settings
from src.livekit.tokens import make_browser_token
from src.logger import logger

router = APIRouter(tags=["livekit"])


class TokenRequest(BaseModel):
    """Identity and TTL for the issued JWT.

    `identity` should be unique per browser tab so LiveKit can route
    presence updates correctly. The debug UI uses a per-tab random ID
    in localStorage.
    """

    identity: str = Field(..., min_length=1, max_length=128)
    ttl_seconds: int = Field(3600, ge=60, le=86_400)


class TokenResponse(BaseModel):
    """The minted JWT plus the LiveKit server URL the client should connect to."""

    token: str
    url: str
    room: str
    identity: str
    ttl_seconds: int


@router.post("/sessions/{session_id}/token", response_model=TokenResponse)
async def issue_browser_token(
    request: Request,
    session_id: str,
    body: TokenRequest,
) -> TokenResponse:
    """Mint a LiveKit JWT scoped to `session_id` (== room name)."""
    if not settings.livekit.API_KEY or not settings.livekit.API_SECRET:
        raise HTTPException(
            status_code=503,
            detail="LiveKit is not configured — set LIVEKIT_API_KEY and LIVEKIT_API_SECRET.",
        )

    # Eagerly ensure the server-side bridge is up so the very first
    # audio frame the browser publishes lands in a room with a
    # subscriber ready. This makes "click button → speak → see
    # captions" a single round-trip.
    livekit_manager = request.app.state.livekit_manager
    try:
        await livekit_manager.ensure_session(session_id)
    except Exception as exc:  # noqa: BLE001
        # Don't fail the token issuance if the bridge can't be built —
        # the browser still has a valid JWT; the next audio chunk will
        # surface the bridge problem in the dashboard.
        logger.warning(
            "Failed to pre-build bridge for session={} during token mint: {}",
            session_id,
            exc,
        )

    token = make_browser_token(
        room=session_id,
        identity=body.identity,
        api_key=settings.livekit.API_KEY,
        api_secret=settings.livekit.API_SECRET,
        ttl_seconds=body.ttl_seconds,
    )
    return TokenResponse(
        token=token,
        url=settings.livekit.URL,
        room=session_id,
        identity=body.identity,
        ttl_seconds=body.ttl_seconds,
    )