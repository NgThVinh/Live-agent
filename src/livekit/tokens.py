"""LiveKit access-token minting.

Two kinds of tokens are minted here:

- **Server token**: joins a room as identity `scribe`, can subscribe but
  cannot publish. This is what the clinical-scribe FastAPI process uses
  to listen to a room.
- **Browser token**: joins a room as a user-supplied identity (typically
  the doctor or patient's display name), can both publish and subscribe.
  Mints with a 1-hour default TTL.

Tokens are signed with the project's LiveKit API key/secret using
`livekit.api.AccessToken`. The result is a standard HS256 JWT; consumers
verify by sending it to the LiveKit server as `?access_token=...`.
"""

from __future__ import annotations

from datetime import timedelta

from livekit.api import AccessToken, VideoGrants


_SERVER_IDENTITY = "scribe"
"""Fixed identity for the clinical-scribe server. Lets the doctor / patient
recognize the silent listener in the participant list."""


def make_server_token(
    room: str,
    *,
    api_key: str,
    api_secret: str,
) -> str:
    """Mint a token for the server to join a room as a silent listener.

    Args:
        room: LiveKit room name. We map this 1:1 to clinical-scribe
            session id (see design spec §2).
        api_key: LiveKit Cloud project API key.
        api_secret: LiveKit Cloud project API secret.

    Returns:
        JWT string suitable for `room.connect(url, token)`.
    """
    at = AccessToken(api_key, api_secret)
    at.with_identity(_SERVER_IDENTITY)
    at.with_grants(
        VideoGrants(
            room_join=True,
            room=room,
            can_subscribe=True,
            can_publish=False,
            can_publish_data=False,
        )
    )
    return at.to_jwt()


def make_browser_token(
    room: str,
    identity: str,
    *,
    api_key: str,
    api_secret: str,
    ttl_seconds: int = 3600,
) -> str:
    """Mint a token for a browser to join a room as a publisher.

    Args:
        room: LiveKit room name.
        identity: User-supplied identity (e.g. doctor's display name).
            Becomes the LiveKit participant identity and is what other
            participants see.
        api_key: LiveKit Cloud project API key.
        api_secret: LiveKit Cloud project API secret.
        ttl_seconds: Token lifetime. Defaults to 1 hour.

    Returns:
        JWT string suitable for `room.connect(url, token)` in the browser.
    """
    at = AccessToken(api_key, api_secret)
    at.with_identity(identity)
    at.with_ttl(timedelta(seconds=ttl_seconds))
    at.with_grants(
        VideoGrants(
            room_join=True,
            room=room,
            can_subscribe=True,
            can_publish=True,
        )
    )
    return at.to_jwt()
