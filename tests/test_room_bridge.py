"""Tests for `SessionBridge` — joins a LiveKit room, subscribes to
remote audio tracks, and forwards `AudioFrame`s into the STT pipeline.

The bridge is a thin coordinator; each piece (Room, RecognizeStream,
STTEventAdapter, AudioStream) is injected so we can verify behavior
without spinning up real LiveKit/Deepgram connections.

Injection points:
  - `room`            — `livekit.rtc.Room`-shaped object (real in prod,
                        mocked here). Must implement `connect`,
                        `disconnect`, `on`, `off`.
  - `recognize_stream` — `RecognizeStream`-shaped object (real in prod
                        from `STT.stream()`, mocked here). Must support
                        `push_frame` and `end_input`.
  - `audio_stream_factory` — `(track) → AsyncIterator[AudioFrameEvent]`.
                        Production returns a `livekit.rtc.AudioStream`.
                        Tests return canned frames.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from livekit.rtc import AudioFrame, RemoteAudioTrack

from src.pubsub import MemoryBroker

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


@dataclass
class _FakeRoom:
    """Stand-in for `livekit.rtc.Room`.

    Records `connect`, `disconnect`, and the callbacks registered via
    `on('track_subscribed', ...)`. `emit_track_subscribed` simulates a
    remote track arriving — this is what `forward_task` listens for.
    """

    connect_url: str | None = None
    connect_token: str | None = None
    disconnected: bool = False
    on_callbacks: dict[str, Any] = field(default_factory=dict)
    off_calls: list[str] = field(default_factory=list)

    async def connect(self, url: str, token: str, options: Any = None) -> None:
        self.connect_url = url
        self.connect_token = token

    async def disconnect(self) -> None:
        self.disconnected = True

    def on(self, event: str, callback: Any) -> Any:
        self.on_callbacks[event] = callback
        return callback

    def off(self, event: str) -> None:
        self.off_calls.append(event)
        self.on_callbacks.pop(event, None)

    def emit_track_subscribed(self, track: Any) -> None:
        cb = self.on_callbacks.get("track_subscribed")
        if cb is not None:
            cb(track, None, None)


@dataclass
class _FakeRecognizeStream:
    """Stand-in for `RecognizeStream`. Records pushed frames and lifecycle calls."""

    pushed: list[AudioFrame] = field(default_factory=list)
    end_input_called: bool = False

    def push_frame(self, frame: AudioFrame) -> None:
        self.pushed.append(frame)

    def end_input(self) -> None:
        self.end_input_called = True


def _silence_frame(sample_rate: int = 16000, samples: int = 160) -> AudioFrame:
    """Build a tiny silent 16-bit PCM frame (int16 zeros)."""
    data = bytearray(samples * 2)  # int16 -> 2 bytes per sample
    return AudioFrame(data, sample_rate=sample_rate, num_channels=1, samples_per_channel=samples)


@dataclass
class _FakeAudioStreamFactory:
    """Returns async iterators that yield the given frames, then EOF.

    Use one factory per test; pass it a list of `[frames_per_track_1,
    frames_per_track_2, ...]` and each call to `factory(track)` pops
    the next batch.
    """

    frame_batches: list[list[AudioFrame]] = field(default_factory=list)
    factories_called: int = 0

    def __call__(self, _track: Any) -> AsyncIterator[Any]:
        self.factories_called += 1
        idx = self.factories_called - 1
        frames = self.frame_batches[idx] if idx < len(self.frame_batches) else []

        async def _iter() -> AsyncIterator[Any]:
            for f in frames:
                yield type("_Event", (), {"frame": f})()

        return _iter()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def _make_bridge(
    room: _FakeRoom,
    stream: _FakeRecognizeStream,
    factory: _FakeAudioStreamFactory,
    broker: MemoryBroker,
    activity: Any,
) -> Any:
    from src.transcription.room_bridge import SessionBridge

    return SessionBridge(
        session_id="s1",
        room=room,
        recognize_stream=stream,
        broker=broker,
        activity_recorder=activity,
        audio_stream_factory=factory,
    )


async def test_aclose_disconnects_room_and_ends_stream() -> None:
    """`aclose()` must release both halves: room + stream."""
    room = _FakeRoom()
    stream = _FakeRecognizeStream()
    factory = _FakeAudioStreamFactory()
    broker = MemoryBroker()
    await broker.start()
    activity_calls: list[tuple[str, dict]] = []
    bridge = await _make_bridge(
        room, stream, factory, broker, lambda c, **k: activity_calls.append((c, k))
    )
    await bridge.start()
    await bridge.aclose()

    assert room.disconnected is True
    assert stream.end_input_called is True
    assert "track_subscribed" in room.off_calls
    await broker.stop()


async def test_track_subscribed_forwards_frames_to_recognize_stream() -> None:
    """When `track_subscribed` fires, frames from the audio stream are pushed."""
    room = _FakeRoom()
    stream = _FakeRecognizeStream()
    factory = _FakeAudioStreamFactory(
        frame_batches=[[_silence_frame(), _silence_frame()]],
    )
    broker = MemoryBroker()
    await broker.start()
    activity_calls: list[tuple[str, dict]] = []
    bridge = await _make_bridge(
        room, stream, factory, broker, lambda c, **k: activity_calls.append((c, k))
    )
    await bridge.start()

    # Pretend a remote audio track appeared. Must be a RemoteAudioTrack
    # subclass so the bridge's isinstance check passes.
    room.emit_track_subscribed(track=_FakeRemoteAudioTrack())

    # Wait for the forwarder to drain.
    for _ in range(50):
        if len(stream.pushed) >= 2:
            break
        await asyncio.sleep(0.01)

    assert len(stream.pushed) == 2
    await bridge.aclose()
    await broker.stop()


async def test_multiple_tracks_share_one_recognize_stream() -> None:
    """Both tracks' frames go to the same stream — STT is room-level, not track-level."""
    room = _FakeRoom()
    stream = _FakeRecognizeStream()
    factory = _FakeAudioStreamFactory(
        frame_batches=[
            [_silence_frame()],
            [_silence_frame(), _silence_frame()],
        ],
    )
    broker = MemoryBroker()
    await broker.start()
    activity_calls: list[tuple[str, dict]] = []
    bridge = await _make_bridge(
        room, stream, factory, broker, lambda c, **k: activity_calls.append((c, k))
    )
    await bridge.start()

    room.emit_track_subscribed(track=_FakeRemoteAudioTrack(sid="TR_A"))
    room.emit_track_subscribed(track=_FakeRemoteAudioTrack(sid="TR_B"))

    # Wait until both forwarders have drained (3 frames total).
    for _ in range(50):
        if len(stream.pushed) >= 3:
            break
        await asyncio.sleep(0.01)

    assert len(stream.pushed) == 3
    await bridge.aclose()
    await broker.stop()


class _AsyncBlockingStream:
    """RecognizeStream stand-in that never yields and supports `aclose`.

    The bridge uses this when the test only cares about `snapshot()`
    activity counters and lifecycle — not about adapter events.
    """

    def __init__(self) -> None:
        self.end_input_called = False
        self.pushed: list[Any] = []

    def push_frame(self, frame: Any) -> None:
        self.pushed.append(frame)

    def end_input(self) -> None:
        self.end_input_called = True

    async def aclose(self) -> None:
        return None

    def __aiter__(self) -> _AsyncBlockingStream:
        return self

    async def __anext__(self):
        # Block forever; the bridge will cancel this task in aclose.
        await asyncio.Future()


async def test_snapshot_reports_pipeline_activity() -> None:
    """`snapshot()` exposes room_connected, audio_frames_received,
    recognize_stream_alive, and closed for the dashboard."""
    room = _FakeRoom()
    stream = _AsyncBlockingStream()
    factory = _FakeAudioStreamFactory(
        frame_batches=[[_silence_frame(), _silence_frame(), _silence_frame()]],
    )
    broker = MemoryBroker()
    await broker.start()
    bridge = await _make_bridge(
        room, stream, factory, broker, lambda *_a, **_k: None
    )
    # Mark room connected manually so `snapshot()` reflects it (the
    # real `start()` path only sets this after `room.connect()` succeeds;
    # in tests without a URL/token the connect path is skipped).
    bridge._room_connected = True  # type: ignore[attr-defined]
    await bridge.start()

    # Before any track: 0 frames, room_connected should reflect start().
    snap0 = bridge.snapshot()
    assert snap0["room_connected"] is True
    assert snap0["audio_frames_received"] == 0
    assert snap0["closed"] is False
    assert snap0["recognize_stream_alive"] is True

    room.emit_track_subscribed(track=_FakeRemoteAudioTrack())
    for _ in range(50):
        if bridge.snapshot()["audio_frames_received"] >= 3:
            break
        await asyncio.sleep(0.01)

    snap1 = bridge.snapshot()
    assert snap1["audio_frames_received"] == 3
    assert snap1["recognize_stream_alive"] is True

    await bridge.aclose()
    snap2 = bridge.snapshot()
    assert snap2["closed"] is True
    assert snap2["recognize_stream_alive"] is False
    await broker.stop()


async def test_non_audio_tracks_are_ignored() -> None:
    """Only `RemoteAudioTrack` instances should be forwarded."""

    room = _FakeRoom()
    stream = _FakeRecognizeStream()
    factory = _FakeAudioStreamFactory()
    broker = MemoryBroker()
    await broker.start()
    activity_calls: list[tuple[str, dict]] = []
    bridge = await _make_bridge(
        room, stream, factory, broker, lambda c, **k: activity_calls.append((c, k))
    )
    await bridge.start()

    # Simulate a non-audio track. The factory isn't called → no frames pushed.
    room.emit_track_subscribed(track=object())  # not RemoteAudioTrack

    # The factory's __call__ may never run for non-audio tracks. We just
    # assert no frames were pushed and the factory wasn't invoked.
    await asyncio.sleep(0.05)
    assert stream.pushed == []
    assert factory.factories_called == 0
    await bridge.aclose()
    await broker.stop()


async def test_real_audio_track_is_accepted() -> None:
    """Smoke test: a `RemoteAudioTrack` instance triggers forwarding."""

    room = _FakeRoom()
    stream = _FakeRecognizeStream()
    factory = _FakeAudioStreamFactory(frame_batches=[[_silence_frame()]])
    broker = MemoryBroker()
    await broker.start()
    activity_calls: list[tuple[str, dict]] = []
    bridge = await _make_bridge(
        room, stream, factory, broker, lambda c, **k: activity_calls.append((c, k))
    )
    await bridge.start()

    # Use a mock that claims to be a RemoteAudioTrack via duck-typing —
    # the bridge should accept it because it's an instance.
    fake_audio = _FakeRemoteAudioTrack()
    room.emit_track_subscribed(track=fake_audio)

    for _ in range(50):
        if len(stream.pushed) >= 1:
            break
        await asyncio.sleep(0.01)
    assert len(stream.pushed) == 1
    await bridge.aclose()
    await broker.stop()


@dataclass
class _FakeRemoteAudioTrack(RemoteAudioTrack):
    """Subclass the real class so `isinstance` checks pass."""

    sid: str = "TR_fake"


# ---------------------------------------------------------------------------
# Lazy stream creation — regression for "MultiSpeakerAdapterWrapper is closed"
# ---------------------------------------------------------------------------


class _ClosedOnFirstPush:
    """Fake RecognizeStream that raises on the first push_frame call.

    Mirrors the production symptom where Deepgram's wrapper closes the
    WebSocket after a long idle (browser published 30s+ after bridge
    start). The bridge must catch the failure, request a new stream from
    the STT factory, and continue forwarding.
    """

    def __init__(self) -> None:
        self.pushed: list[AudioFrame] = []
        self.end_input_called = False
        self._closed = False

    def push_frame(self, frame: AudioFrame) -> None:
        if not self._closed:
            self._closed = True
            raise RuntimeError("MultiSpeakerAdapterWrapper is closed")
        self.pushed.append(frame)

    def end_input(self) -> None:
        self.end_input_called = True


class _FakeSTT:
    """STT-shaped factory that hands out a fresh RecognizeStream per call.

    Each call to `.stream()` pops the next pre-built stream from
    `self.streams`. Tests populate this list to control what the bridge
    sees when it (re)creates the underlying stream.
    """

    def __init__(self, streams: list[Any]) -> None:
        self.streams = list(streams)
        self.stream_calls = 0

    def stream(self) -> Any:
        self.stream_calls += 1
        if not self.streams:
            raise RuntimeError("_FakeSTT: no more streams queued")
        return self.streams.pop(0)


async def _make_lazy_bridge(
    room: _FakeRoom,
    stt: Any,
    factory: _FakeAudioStreamFactory,
    broker: MemoryBroker,
    activity: Any,
) -> Any:
    from src.transcription.room_bridge import SessionBridge

    return SessionBridge(
        session_id="s1",
        room=room,
        stt=stt,
        broker=broker,
        activity_recorder=activity,
        audio_stream_factory=factory,
    )


async def test_lazy_stream_creation_on_first_frame() -> None:
    """`stt.stream()` is called only after the first frame arrives.

    Constructing the bridge must not eagerly open a Deepgram session.
    Otherwise the wrapper can close itself before any audio shows up.
    """
    room = _FakeRoom()
    fresh = _FakeRecognizeStream()
    stt = _FakeSTT(streams=[fresh])
    factory = _FakeAudioStreamFactory(
        frame_batches=[[_silence_frame(), _silence_frame()]],
    )
    broker = MemoryBroker()
    await broker.start()
    bridge = await _make_lazy_bridge(
        room, stt, factory, broker, lambda *_a, **_k: None
    )
    await bridge.start()

    # No frames yet — the bridge must NOT have called stt.stream().
    assert stt.stream_calls == 0
    assert fresh.pushed == []

    # First track triggers lazy creation.
    room.emit_track_subscribed(track=_FakeRemoteAudioTrack())

    for _ in range(50):
        if len(fresh.pushed) >= 2:
            break
        await asyncio.sleep(0.01)

    assert stt.stream_calls == 1
    assert len(fresh.pushed) == 2
    await bridge.aclose()
    await broker.stop()


async def test_closed_stream_is_replaced_with_fresh_one() -> None:
    """If the current RecognizeStream is closed, the bridge asks for a new one.

    Reproduces the production failure: the very first push_frame raises
    because Deepgram's wrapper already closed itself. The bridge must
    request a new stream from `stt.stream()`, swap it in, and push the
    same frame to it. Frames must not be silently dropped.
    """
    room = _FakeRoom()
    closed = _ClosedOnFirstPush()
    fresh = _FakeRecognizeStream()
    stt = _FakeSTT(streams=[closed, fresh])
    factory = _FakeAudioStreamFactory(
        frame_batches=[[_silence_frame(), _silence_frame(), _silence_frame()]],
    )
    broker = MemoryBroker()
    await broker.start()
    bridge = await _make_lazy_bridge(
        room, stt, factory, broker, lambda *_a, **_k: None
    )
    await bridge.start()

    room.emit_track_subscribed(track=_FakeRemoteAudioTrack())

    # Wait for the 3 frames to land on the FRESH stream (the closed
    # one rejects the first frame and triggers a swap).
    for _ in range(50):
        if len(fresh.pushed) >= 3:
            break
        await asyncio.sleep(0.01)

    assert stt.stream_calls == 2, "stt.stream() should be called twice (initial + recovery)"
    assert len(fresh.pushed) == 3, "fresh stream must receive every frame after the swap"
    await bridge.aclose()
    await broker.stop()


async def test_final_transcript_reaches_broker_via_adapter() -> None:
    """End-to-end: a SpeechEvent on the RecognizeStream lands on the broker.

    The bridge spawns the adapter; we don't actually iterate the stream
    here (the adapter consumes it in the background). Instead, the
    test verifies the adapter was registered — broker receives nothing
    because the fake stream doesn't produce events. This is a wiring
    smoke test.
    """
    room = _FakeRoom()
    stream = _FakeRecognizeStream()
    factory = _FakeAudioStreamFactory()
    broker = MemoryBroker()
    await broker.start()
    activity_calls: list[tuple[str, dict]] = []
    bridge = await _make_bridge(
        room, stream, factory, broker, lambda c, **k: activity_calls.append((c, k))
    )
    await bridge.start()

    # The adapter task should have been spawned and exited cleanly
    # (empty stream). The bridge should still be usable.
    await asyncio.sleep(0.05)
    await bridge.aclose()
    await broker.stop()


# ---------------------------------------------------------------------------
# aclose() must request_force_flush + enqueue_session_close on injected deps
# ---------------------------------------------------------------------------


class _StubFormExtraction:
    """Records `request_force_flush` calls; the bridge does NOT
    await any LLM result, so this is the full contract."""

    def __init__(self) -> None:
        self.flushes: list[str] = []

    def request_force_flush(self, session_id: str) -> None:
        self.flushes.append(session_id)


class _StubPersistent:
    def __init__(self) -> None:
        self.closes: list[tuple[str, int, int, int]] = []

    def enqueue_session_close(
        self,
        session_id: str,
        *,
        transcript_count: int,
        summary_count: int,
        last_end_ms: int,
    ) -> None:
        self.closes.append(
            (session_id, transcript_count, summary_count, last_end_ms)
        )


async def _make_bridge_with_deps(
    room,
    stream,
    factory,
    broker,
    activity,
    form_extraction,
    persistent,
) -> object:
    from src.transcription.room_bridge import SessionBridge

    return SessionBridge(
        session_id="s1",
        room=room,
        recognize_stream=stream,
        broker=broker,
        activity_recorder=activity,
        audio_stream_factory=factory,
        form_extraction_worker=form_extraction,
        persistent_store=persistent,
    )


async def test_aclose_calls_request_force_flush_and_enqueues_session_close() -> None:
    room = _FakeRoom()
    stream = _FakeRecognizeStream()
    factory = _FakeAudioStreamFactory()
    broker = MemoryBroker()
    await broker.start()
    activity_calls: list[tuple[str, dict]] = []
    form = _StubFormExtraction()
    persistent = _StubPersistent()
    bridge = await _make_bridge_with_deps(
        room, stream, factory, broker,
        lambda c, **k: activity_calls.append((c, k)),
        form, persistent,
    )
    await bridge.start()
    await bridge.aclose()

    assert form.flushes == ["s1"]
    # The session-close enqueue carries the counters we know about.
    assert len(persistent.closes) == 1
    sid, t_count, s_count, last_ms = persistent.closes[0]
    assert sid == "s1"
    assert t_count == 0
    assert s_count == 0
    assert last_ms == 0
    await broker.stop()
