"""`SessionBridge` — per-session LiveKit coordinator.

Owns three concurrent lifecycles for one `session_id`:

  1. **Room**        — joins the LiveKit room as a silent listener
                       (`can_publish=False`, `can_subscribe=True`).
  2. **AudioForwarder** — for every `RemoteAudioTrack` that joins,
                          wraps it in an `AudioStream` and pushes
                          `AudioFrame`s into the `RecognizeStream`.
  3. **STTEventAdapter** — drains `SpeechEvent`s from the
                          `RecognizeStream` and publishes
                          `TranscriptSegment`s to the broker.

The bridge is the unit of "one scribe session". `LiveKitRoomManager`
keeps a refcounted registry of bridges — each new browser/test
participant bumps the refcount; on last release the bridge is closed.

Construction
------------
The default path is `SessionBridge.create(session_id, *, url, api_key,
api_secret, stt, broker, ...)`, which mints a server token, constructs
a real `livekit.rtc.Room`, opens a real `RecognizeStream` from
`stt.stream()`, and wires the production `AudioStream` factory. Tests
construct `SessionBridge` directly with fakes; see `test_room_bridge.py`.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Protocol

from livekit.agents.stt import RecognizeStream
from livekit.api import AccessToken, VideoGrants
from livekit.rtc import AudioStream, RemoteAudioTrack, Room, RoomOptions

from src.logger import logger
from src.pubsub import MessageBroker
from src.transcription.event_adapter import ActivityRecorder, STTEventAdapter

if TYPE_CHECKING:
    from livekit.agents.stt import STT


# Each entry in the AudioStream is an AudioFrameEvent with `.frame` —
# we use Any here to keep the bridge importable without pulling in
# `AudioFrameEvent` (which is fine but redundant).
AudioStreamEvent = Any
AudioStreamFactory = Callable[[Any], AsyncIterator[AudioStreamEvent]]


class _HasConnect(Protocol):
    """Shape required by `aclose()`; lets tests pass a fake Room."""

    async def connect(
        self, url: str, token: str, options: RoomOptions = ...
    ) -> object: ...
    async def disconnect(self) -> None: ...
    def on(self, event: str, callback: Any) -> Any: ...
    def off(self, event: str) -> None: ...


def _default_audio_stream_factory(
    track: RemoteAudioTrack,
    *,
    sample_rate: int = 16000,
    num_channels: int = 1,
) -> AsyncIterator[AudioStreamEvent]:
    """Production factory: returns a `livekit.rtc.AudioStream`.

    Deepgram expects 16 kHz mono. We pin both at the bridge boundary so
    individual plugins don't need to know the format.
    """
    return AudioStream(  # type: ignore[return-value]
        track,
        sample_rate=sample_rate,
        num_channels=num_channels,
    )


def _mint_server_token(
    room: str,
    *,
    api_key: str,
    api_secret: str,
    ttl_seconds: int = 3600,
) -> str:
    """Mint a JWT for the scribe's own room membership.

    `can_publish=False` — we never publish audio. `can_subscribe=True`
    is the whole reason we're in the room.
    """
    grants = VideoGrants(
        room_join=True,
        room=room,
        can_publish=False,
        can_subscribe=True,
    )
    return (
        AccessToken(api_key, api_secret)
        .with_identity("scribe")
        .with_grants(grants)
        .with_ttl(timedelta(seconds=ttl_seconds))
        .to_jwt()
    )


class SessionBridge:
    """One-session LiveKit coordinator. See module docstring."""

    def __init__(
        self,
        *,
        session_id: str,
        room: _HasConnect,
        broker: MessageBroker,
        activity_recorder: ActivityRecorder,
        recognize_stream: RecognizeStream | None = None,
        stt: STT | None = None,
        audio_stream_factory: AudioStreamFactory | None = None,
        url: str | None = None,
        token: str | None = None,
        room_options: RoomOptions | None = None,
        form_extraction_worker: object | None = None,
        persistent_store: object | None = None,
    ) -> None:
        if recognize_stream is None and stt is None:
            raise ValueError(
                "SessionBridge requires either `recognize_stream` (legacy "
                "tests) or `stt` (production; streams created lazily on first frame)."
            )
        self._session_id = session_id
        self._room = room
        # Production path: keep the STT instance and mint streams on demand.
        # Test path: use the pre-built stream directly. Either way the
        # bridge swaps the underlying stream when the current one is closed
        # by the upstream provider (Deepgram's WebSocket closes itself
        # after idle — that's the "MultiSpeakerAdapterWrapper is closed"
        # symptom we hit on the first published frame).
        self._stt = stt
        self._stream: RecognizeStream | None = recognize_stream
        self._broker = broker
        self._activity = activity_recorder
        self._audio_stream_factory: AudioStreamFactory = (
            audio_stream_factory or _default_audio_stream_factory
        )
        self._url = url
        self._token = token
        self._room_options = room_options

        self._adapter: STTEventAdapter | None = None
        self._adapter_task: asyncio.Task[None] | None = None
        self._forwarder_tasks: set[asyncio.Task[None]] = set()
        self._closed = False
        # Set in `start()` once `room.connect` has resolved. Lets
        # callers await readiness without polling internals.
        self._ready = asyncio.Event()
        self._track_cb: Any = None
        # Activity counters surfaced via `snapshot()` for the dashboard.
        self._room_connected = False
        self._frames_received = 0
        # Coalesces concurrent "create a new stream" requests so two
        # forwarders racing on the same closed stream don't mint two
        # replacement streams.
        self._stream_lock = asyncio.Lock()
        self._form_extraction = form_extraction_worker
        self._persistent = persistent_store
        self._transcript_count = 0
        self._summary_count = 0
        self._last_end_ms = 0

    @classmethod
    async def create(
        cls,
        session_id: str,
        *,
        url: str,
        api_key: str,
        api_secret: str,
        stt: STT,
        broker: MessageBroker,
        activity_recorder: ActivityRecorder,
        room_options: RoomOptions | None = None,
        form_extraction_worker: object | None = None,
        persistent_store: object | None = None,
    ) -> SessionBridge:
        """Production constructor. Mints a server token + opens a real stream."""
        token = _mint_server_token(session_id, api_key=api_key, api_secret=api_secret)
        room = Room()
        # Note: no longer calls `stt.stream()` here. The stream is created
        # lazily on the first audio frame so we don't open a Deepgram
        # session that sits idle until the browser publishes (which can
        # be minutes later and lets the upstream provider close us).
        return cls(
            session_id=session_id,
            room=room,
            stt=stt,
            broker=broker,
            activity_recorder=activity_recorder,
            url=url,
            token=token,
            room_options=room_options,
            form_extraction_worker=form_extraction_worker,
            persistent_store=persistent_store,
        )

    async def _ensure_stream_unlocked(self) -> None:
        """Caller MUST hold `self._stream_lock`. Creates the stream
        and starts a fresh adapter task against it. Used by both the
        first-frame path and the recovery path."""
        if self._stt is None:
            raise RuntimeError(
                "SessionBridge has no STT to mint a new stream from."
            )
        logger.info(
            "Creating STT stream (session={})",
            self._session_id,
        )
        self._stream = self._stt.stream()
        self._adapter = STTEventAdapter(
            self._session_id,
            recognize_stream=self._stream,
            broker=self._broker,
            activity_recorder=self._activity,
        )
        self._adapter_task = asyncio.create_task(
            self._adapter.run(), name=f"stt-adapter:{self._session_id}"
        )

    async def _replace_closed_stream(self, exc: Exception) -> RecognizeStream:
        """Drop the closed stream, mint a new one, restart the adapter."""
        async with self._stream_lock:
            logger.warning(
                "STT stream closed, recreating (session={}): {}",
                self._session_id,
                exc,
            )
            self._stream = None
            # Cancel any adapter still pointing at the closed stream.
            if self._adapter_task is not None and not self._adapter_task.done():
                self._adapter_task.cancel()
                try:
                    await self._adapter_task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
            if self._stt is None:
                raise
            self._stream = self._stt.stream()
            self._adapter = STTEventAdapter(
                self._session_id,
                recognize_stream=self._stream,
                broker=self._broker,
                activity_recorder=self._activity,
            )
            self._adapter_task = asyncio.create_task(
                self._adapter.run(), name=f"stt-adapter:{self._session_id}"
            )
            return self._stream

    async def start(self) -> None:
        """Connect to the room, register the track handler, spawn the adapter.

        Idempotent: calling twice is a no-op (we track via `_ready`).
        """
        if self._ready.is_set():
            return
        if self._url is not None and self._token is not None:
            await self._room.connect(
                self._url, self._token, options=self._room_options or RoomOptions()
            )
            self._room_connected = True
            logger.info("SessionBridge connected to room={}", self._session_id)

        # If the caller pre-built a RecognizeStream (legacy test path),
        # wire the adapter against it now. The production path leaves
        # the adapter task to `_ensure_stream()` so we don't open a
        # Deepgram session at bridge-construction time.
        if self._stream is not None:
            self._adapter = STTEventAdapter(
                self._session_id,
                recognize_stream=self._stream,
                broker=self._broker,
                activity_recorder=self._activity,
            )
            self._adapter_task = asyncio.create_task(
                self._adapter.run(), name=f"stt-adapter:{self._session_id}"
            )

        # Register the track handler. We use the same handler for
        # `track_subscribed` regardless of track type; the handler
        # filters for audio before spawning a forwarder.
        self._track_cb = self._on_track_subscribed
        self._room.on("track_subscribed", self._track_cb)

        # Also log `track_published` so we can distinguish "browser never
        # published" from "browser published but server didn't subscribe".
        # This is purely diagnostic — no behavior depends on it.
        def _on_published(publication: Any, participant: Any) -> None:
            kind = getattr(publication, "kind", "?")
            source = getattr(publication, "source", "?")
            identity = getattr(participant, "identity", "?")
            logger.info(
                "Remote track published (session={} participant={} kind={} source={})",
                self._session_id,
                identity,
                kind,
                source,
            )

        self._room.on("track_published", _on_published)

        self._ready.set()

    async def aclose(self) -> None:
        """Release all resources in order. Safe to call multiple times."""
        if self._closed:
            return
        self._closed = True
        logger.info("SessionBridge closing session={}", self._session_id)

        # 1. Force-flush the form-extraction buffer for this session. The
        #    call is fire-and-forget; we do not block on the LLM result.
        if self._form_extraction is not None:
            try:
                self._form_extraction.request_force_flush(self._session_id)
            except Exception:  # noqa: BLE001
                logger.exception(
                    "request_force_flush failed for session={}", self._session_id
                )

        # 2. Persist a session-close marker.
        if self._persistent is not None:
            try:
                self._persistent.enqueue_session_close(
                    self._session_id,
                    transcript_count=self._transcript_count,
                    summary_count=self._summary_count,
                    last_end_ms=self._last_end_ms,
                )
            except Exception:  # noqa: BLE001
                logger.exception(
                    "enqueue_session_close failed for session={}", self._session_id
                )

        # 1. Stop receiving new tracks.
        if self._track_cb is not None:
            try:
                self._room.off("track_subscribed")
            except Exception:  # noqa: BLE001
                # Some test fakes don't have `off`; ignore.
                pass

        # 2. End the STT input so the RecognizeStream and the adapter
        #    both shut down cleanly.
        try:
            self._stream.end_input()
        except Exception:  # noqa: BLE001
            pass

        # 3. Cancel any in-flight audio forwarders.
        for t in list(self._forwarder_tasks):
            t.cancel()
        if self._forwarder_tasks:
            await asyncio.gather(*self._forwarder_tasks, return_exceptions=True)
        self._forwarder_tasks.clear()

        # 4. Wait for the adapter to drain.
        if self._adapter_task is not None:
            try:
                await asyncio.wait_for(self._adapter_task, timeout=2.0)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):  # noqa: BLE001
                # The adapter will exit once the stream EOFs. If it
                # hasn't, force it.
                self._adapter_task.cancel()
                try:
                    await self._adapter_task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass

        # 5. Disconnect from the room.
        try:
            await self._room.disconnect()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Room disconnect raised (ignored): {}", exc)

    def _on_track_subscribed(
        self,
        track: Any,
        publication: Any,
        participant: Any,
    ) -> None:
        """Handle a `track_subscribed` event from the room."""
        identity = getattr(participant, "identity", "?")
        kind = getattr(publication, "kind", "?")
        logger.info(
            "Track subscribed (session={} participant={} kind={} sid={} class={})",
            self._session_id,
            identity,
            kind,
            getattr(track, "sid", "?"),
            type(track).__name__,
        )
        if not isinstance(track, RemoteAudioTrack):
            return
        task = asyncio.create_task(
            self._forward_track(track), name=f"audio-fwd:{track.sid}"
        )
        self._forwarder_tasks.add(task)
        task.add_done_callback(self._forwarder_tasks.discard)

    async def _forward_track(self, track: RemoteAudioTrack) -> None:
        """Push every frame from `track`'s `AudioStream` into the STT.

        Lazy: the first frame triggers `stt.stream()` so we don't open a
        Deepgram session at bridge-construction time. If the current
        stream is closed (Deepgram drops idle sessions, or any other
        upstream error), we replace it with a fresh one and continue
        pushing — frames must not be silently dropped on a transient
        provider error.
        """
        logger.debug(
            "Forwarding audio track sid={} for session={}",
            track.sid,
            self._session_id,
        )
        iterator = self._audio_stream_factory(track)
        try:
            async for event in iterator:
                frame = event.frame
                self._frames_received += 1
                # NOTE: the bridge counts audio frames, not STT segments.
                # The session-close audit event reports `transcript_count =
                # _frames_received` as an upper bound; the
                # `FormExtractionWorker` records the actual STT segments
                # it processes. The bridge can't see the STT output here
                # because it flows through the broker.
                self._transcript_count = self._frames_received
                # `_last_end_ms` requires decoding the audio end time,
                # which the bridge does not do. Stay at 0 rather than
                # fabricate a number.
                self._last_end_ms = 0
                # First frame (or after a recovery) — make sure the
                # RecognizeStream exists. Both the create and the push
                # happen under the same lock so two forwarders can't
                # race on the same closed stream.
                async with self._stream_lock:
                    if self._stream is None:
                        await self._ensure_stream_unlocked()
                    stream = self._stream
                try:
                    stream.push_frame(frame)
                except Exception as exc:  # noqa: BLE001
                    # Stream is closed (or any other transient push
                    # error). Replace it and retry the same frame once.
                    new_stream = await self._replace_closed_stream(exc)
                    new_stream.push_frame(frame)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Audio forwarder failed (session={} track={}): {}",
                self._session_id,
                getattr(track, "sid", "?"),
                exc,
            )

    async def _ensure_stream_unlocked(self) -> None:
        """Caller MUST hold `self._stream_lock`. Creates the stream
        and starts a fresh adapter task against it. Used by both the
        first-frame path and the recovery path."""
        if self._stt is None:
            raise RuntimeError(
                "SessionBridge has no STT to mint a new stream from."
            )
        logger.info(
            "Creating STT stream (session={})",
            self._session_id,
        )
        self._stream = self._stt.stream()
        self._adapter = STTEventAdapter(
            self._session_id,
            recognize_stream=self._stream,
            broker=self._broker,
            activity_recorder=self._activity,
        )
        self._adapter_task = asyncio.create_task(
            self._adapter.run(), name=f"stt-adapter:{self._session_id}"
        )

    async def wait_ready(self) -> None:
        """Block until `start()` has connected + registered the handler."""
        await self._ready.wait()

    def snapshot(self) -> dict[str, object]:
        """Read-only activity snapshot for the dashboard.

        Returned fields:
          * `room_connected` — `True` once `room.connect()` resolved
            successfully in `start()`.
          * `audio_frames_received` — counter incremented for every
            `AudioFrame` pushed into the `RecognizeStream` across all
            subscribed tracks.
          * `recognize_stream_alive` — `True` while the adapter task is
            still running (i.e. the stream is being drained and events
            can still surface).
          * `closed` — `True` once `aclose()` has been entered.
        """
        return {
            "room_connected": self._room_connected,
            "audio_frames_received": self._frames_received,
            "recognize_stream_alive": (
                self._adapter_task is not None
                and not self._adapter_task.done()
            ),
            "closed": self._closed,
        }

    def stt_buffer_snapshot(self) -> list[object]:
        """Current per-speaker partial transcripts, or `[]` if no
        adapter is wired (e.g. bridge hasn't started yet)."""
        if self._adapter is None:
            return []
        return self._adapter.snapshot()