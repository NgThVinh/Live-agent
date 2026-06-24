"""End-to-end test: LiveKit room → STTEventAdapter → broker.

This test exercises the *real* LiveKit round-trip — a server-side
`Room` joins a session, subscribes to a published audio track, and
the `STTEventAdapter` translates `SpeechEvent`s into
`TranscriptSegment`s onto the broker.

It is **opt-in**: skip unless `LIVEKIT_E2E=1` is set and
`LIVEKIT_E2E_URL` / `_API_KEY` / `_API_SECRET` point at a reachable
LiveKit server (local `livekit-server` container or LiveKit Cloud).

We use a stub `STT` here — the goal of this test is the room → STT
→ broker wiring, not the accuracy of any particular STT backend.
Deepgram correctness is exercised in unit tests with a mocked
recognize stream.
"""

from __future__ import annotations

import asyncio
import os

import pytest

from src.pubsub import MemoryBroker, topic_transcript
from src.schemas.transcript import TranscriptSegment
from src.transcription.event_adapter import STTEventAdapter
from src.transcription.role_resolver import RoleResolver


_REQUIRED_ENV_FOR_SKIP = (
    "LIVEKIT_E2E_URL",
    "LIVEKIT_E2E_API_KEY",
    "LIVEKIT_E2E_API_SECRET",
)


def _e2e_enabled() -> bool:
    if os.environ.get("LIVEKIT_E2E") != "1":
        return False
    return all(os.environ.get(k) for k in _REQUIRED_ENV_FOR_SKIP)


pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not _e2e_enabled(),
        reason=(
            "Set LIVEKIT_E2E=1 and LIVEKIT_E2E_{URL,API_KEY,API_SECRET} "
            "to run the LiveKit room E2E test."
        ),
    ),
]


def _silence_audio_frame(duration_s: float = 0.1, sample_rate: int = 16_000):
    """LiveKit AudioFrame of silence at 16 kHz mono."""
    from livekit.rtc import AudioFrame

    n = int(duration_s * sample_rate)
    return AudioFrame(
        b"\x00\x00" * n,
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=n,
    )


class _StubRecognizeStream:
    """Stand-in for a LiveKit `RecognizeStream` that emits one final transcript."""

    def __init__(self) -> None:
        from livekit.agents.stt import (
            SpeechData,
            SpeechEvent,
            SpeechEventType,
        )
        from livekit.agents.language import LanguageCode

        self._final_emitted = False
        self._final = SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[
                SpeechData(
                    language=LanguageCode("en"),
                    text="hello world",
                    start_time=0.0,
                    end_time=0.5,
                )
            ],
        )

    async def push_frame(self, frame) -> None:  # type: ignore[no-untyped-def]
        return None

    async def aclose(self) -> None:
        return None

    async def end_input(self) -> None:
        return None

    def __aiter__(self) -> "_StubRecognizeStream":
        return self

    async def __anext__(self):
        if self._final_emitted:
            raise StopAsyncIteration
        self._final_emitted = True
        return self._final


async def test_room_to_transcript_segment_round_trip() -> None:
    """A real LiveKit room + a published track → STTEventAdapter → broker.

    Steps:
      1. Join a session as a subscriber (server-side bridge).
      2. Join the same session as a publisher (fake "browser").
      3. The publisher captures a few silence frames into the track.
      4. The subscriber's adapter (with a stub STT) emits a final
         transcript.
      5. The broker surfaces that transcript as a `TranscriptSegment`.
    """
    import livekit.rtc as rtc
    from livekit.api import AccessToken, VideoGrants

    url = os.environ["LIVEKIT_E2E_URL"]
    api_key = os.environ["LIVEKIT_E2E_API_KEY"]
    api_secret = os.environ["LIVEKIT_E2E_API_SECRET"]

    session_id = "e2e-room-1"

    def _mint(identity: str, *, sub: bool) -> str:
        grants = VideoGrants(
            room=session_id,
            room_join=True,
            can_subscribe=sub,
            can_publish=not sub,
        )
        return (
            AccessToken(api_key=api_key, api_secret=api_secret)
            .with_identity(identity)
            .with_grants(grants)
            .to_jwt()
        )

    sub_token = _mint("e2e-subscriber", sub=True)
    pub_token = _mint("e2e-publisher", sub=False)

    broker = MemoryBroker()
    await broker.start()

    sub_room = rtc.Room()
    pub_room = rtc.Room()
    await sub_room.connect(url, sub_token)
    await pub_room.connect(url, pub_token)

    recognize_stream = _StubRecognizeStream()
    adapter = STTEventAdapter(
        session_id=session_id,
        recognize_stream=recognize_stream,
        broker=broker,
        role_resolver=RoleResolver(),
    )
    adapter_task = asyncio.create_task(adapter.run(), name="e2e-adapter")

    try:
        # Subscribe side: when an audio track arrives, push a few
        # silence frames into the recognize stream so the stub emits.
        async def _on_track(track, *_args):  # type: ignore[no-untyped-def]
            try:
                # Track is a `RemoteAudioTrack` — we don't actually
                # need to decode it for the stub STT, but pushing
                # frames ensures the iterator chain gets exercised.
                for _ in range(3):
                    await recognize_stream.push_frame(_silence_audio_frame())
            except Exception:
                pass

        sub_room.on("track_subscribed", _on_track)

        # Publish side: create an audio source + track and capture
        # a few silence frames so the subscriber sees the track.
        source = rtc.AudioSource(16_000, 1)
        local_track = rtc.LocalAudioTrack.create_audio_track("mic", source)
        await pub_room.local_participant.publish_track(local_track)
        for _ in range(5):
            await source.capture_frame(_silence_audio_frame())

        # Wait for the final transcript on the broker.
        async with broker.subscribe(topic_transcript(session_id)) as sub:
            msg = await asyncio.wait_for(sub.get(), timeout=10.0)
            assert isinstance(msg, TranscriptSegment)
            assert msg.session_id == session_id
            assert msg.text == "hello world"
    finally:
        await sub_room.disconnect()
        await pub_room.disconnect()
        adapter_task.cancel()
        try:
            await adapter_task
        except (asyncio.CancelledError, Exception):
            pass
        await broker.stop()