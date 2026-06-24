"""`RoomPublisher` — joins a LiveKit room and publishes an audio track.

The publish path is the symmetric counterpart of `SessionBridge`'s
subscribe path:

  - `SessionBridge` joins the room as a silent listener and
    forwards `RemoteAudioTrack`s into the STT pipeline.
  - `RoomPublisher` joins the room with `can_publish=True` and exposes
    `push_frame()` so test endpoints (and any future server-side audio
    producers) can inject audio into the pipeline without a browser.

A `RoomPublisher` is owned by a `LiveKitRoomManager` keyed by session_id
and refcounted alongside the bridge — when the last test client (or
bridge) releases, the publisher disconnects.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta

from livekit import rtc
from livekit.api import AccessToken, VideoGrants

from src.logger import logger


class RoomPublisher:
    """Publishes a single mono audio track to a LiveKit room."""

    def __init__(
        self,
        *,
        session_id: str,
        url: str,
        api_key: str,
        api_secret: str,
        sample_rate: int = 16_000,
        num_channels: int = 1,
        identity: str = "test-publisher",
    ) -> None:
        self._session_id = session_id
        self._url = url
        self._api_key = api_key
        self._api_secret = api_secret
        self._sample_rate = sample_rate
        self._num_channels = num_channels
        self._identity = identity

        self._room = rtc.Room()
        self._source: rtc.AudioSource | None = None
        self._track: rtc.LocalAudioTrack | None = None
        self._connected = False
        self._closed = False
        # Frames pushed while the room is connecting or after it's
        # closed are silently dropped. We log them for diagnostics.
        self._frames_pushed: int = 0
        self._frames_dropped: int = 0

    def _mint_token(self) -> str:
        grants = VideoGrants(
            room_join=True,
            room=self._session_id,
            can_publish=True,
            can_subscribe=False,
        )
        return (
            AccessToken(self._api_key, self._api_secret)
            .with_identity(self._identity)
            .with_grants(grants)
            .with_ttl(timedelta(seconds=3600))
            .to_jwt()
        )

    async def start(self) -> None:
        """Connect the room, create the audio source, publish the track."""
        if self._connected:
            return
        token = self._mint_token()
        await self._room.connect(self._url, token)
        self._source = rtc.AudioSource(self._sample_rate, self._num_channels)
        self._track = rtc.LocalAudioTrack.create_audio_track(
            f"test-{self._session_id}", self._source
        )
        await self._room.local_participant.publish_track(self._track)
        self._connected = True
        logger.info(
            "RoomPublisher connected session={} sample_rate={}",
            self._session_id,
            self._sample_rate,
        )

    async def push_frame(self, frame: rtc.AudioFrame) -> None:
        """Hand an `AudioFrame` to the published track.

        Frames pushed before `start()` completes or after `aclose()` are
        counted as `frames_dropped`. Callers are expected to `await
        start()` before pushing.
        """
        if not self._connected or self._source is None or self._closed:
            self._frames_dropped += 1
            return
        # Validate the frame matches the source's configured rate /
        # channels. LiveKit would otherwise reject internally — fail
        # loudly here so test code doesn't silently mismatch.
        if frame.sample_rate != self._sample_rate:
            raise ValueError(
                f"RoomPublisher sample_rate mismatch: configured="
                f"{self._sample_rate}, frame={frame.sample_rate}"
            )
        if frame.num_channels != self._num_channels:
            raise ValueError(
                f"RoomPublisher num_channels mismatch: configured="
                f"{self._num_channels}, frame={frame.num_channels}"
            )
        await self._source.capture_frame(frame)
        self._frames_pushed += 1

    async def aclose(self) -> None:
        """Unpublish and disconnect. Idempotent."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._track is not None:
                try:
                    await self._room.local_participant.unpublish_track(self._track.sid)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Unpublish raised (ignored): {}", exc)
        finally:
            try:
                await self._room.disconnect()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Room disconnect raised (ignored): {}", exc)
        logger.info(
            "RoomPublisher closed session={} frames_pushed={} frames_dropped={}",
            self._session_id,
            self._frames_pushed,
            self._frames_dropped,
        )

    @property
    def stats(self) -> dict[str, int]:
        return {
            "frames_pushed": self._frames_pushed,
            "frames_dropped": self._frames_dropped,
        }