"""Tests for LiveKit access-token generation.

Validates that the two token kinds we mint — server (silent listener) and
browser (publisher) — carry the right LiveKit VideoGrants and identity
claims. Uses a local HS256 secret so we can decode the JWTs without
contacting the LiveKit server.
"""

from __future__ import annotations

import jwt

from src.livekit.tokens import make_browser_token, make_server_token


_API_KEY = "APIkey1234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_API_SECRET = "APIsecret4567890abcdefghijklmnopqrstuvwxyzABCDEFGHIJ"


def _decode(tok: str) -> dict[str, object]:
    return jwt.decode(tok, _API_SECRET, algorithms=["HS256"])


def test_server_token_is_silent_listener() -> None:
    tok = make_server_token("room-abc", api_key=_API_KEY, api_secret=_API_SECRET)
    claims = _decode(tok)
    assert claims["sub"] == "scribe"
    video = claims["video"]
    assert video["room"] == "room-abc"
    assert video["roomJoin"] is True
    assert video["canSubscribe"] is True
    # Server is a passive listener — no publish rights
    assert video["canPublish"] is False


def test_browser_token_can_publish() -> None:
    tok = make_browser_token(
        "room-abc", "doctor-jane", api_key=_API_KEY, api_secret=_API_SECRET
    )
    claims = _decode(tok)
    assert claims["sub"] == "doctor-jane"
    video = claims["video"]
    assert video["room"] == "room-abc"
    assert video["roomJoin"] is True
    assert video["canSubscribe"] is True
    assert video["canPublish"] is True


def test_browser_token_default_ttl() -> None:
    """Default TTL is 1 hour. Claims carry `exp`; sanity check it is in the
    future, not absurdly far out."""
    import time

    tok = make_browser_token(
        "room-abc", "doctor-jane", api_key=_API_KEY, api_secret=_API_SECRET
    )
    claims = _decode(tok)
    exp = claims["exp"]
    now = int(time.time())
    assert exp - now > 60 * 30  # > 30 min
    assert exp - now < 60 * 90  # < 90 min


def test_browser_token_custom_ttl() -> None:
    tok = make_browser_token(
        "room-abc",
        "doctor-jane",
        api_key=_API_KEY,
        api_secret=_API_SECRET,
        ttl_seconds=120,
    )
    claims = _decode(tok)
    # 120s TTL — should be < 5 min
    import time

    exp = claims["exp"]
    now = int(time.time())
    assert exp - now < 60 * 5


def test_tokens_are_different() -> None:
    server = make_server_token("room-abc", api_key=_API_KEY, api_secret=_API_SECRET)
    browser = make_browser_token(
        "room-abc", "doctor-jane", api_key=_API_KEY, api_secret=_API_SECRET
    )
    assert server != browser
