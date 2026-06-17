"""End-to-end integration test for the Deepgram STT path.

Drives a synthetic 1-second silent WAV through:

  WAV → ingress → STT worker → transcript topic → RoleMapper

with the real broker and the real `SttWorker`, but with
`websockets.connect` monkey-patched so we never make a network call.
This catches:
  * the `wait_ready` race fix in the ingress
  * the speaker-label → `SpeakerRole` mapping via the `RoleMapper`
  * the wiring from `_wav.iter_pcm_chunks` through `AudioChunk` and
    into the WebSocket `send()`
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import wave
from collections.abc import AsyncIterator
from typing import Any, ClassVar

import pytest

from src.diarization import MockRoleMapper
from src.pubsub import MemoryBroker, topic_transcript
from src.schemas.audio import AudioChunk
from src.schemas.transcript import SpeakerRole, TranscriptSegment
from src.transcription._wav import iter_pcm_chunks
from src.transcription.deepgram_stt import DeepgramSttService
from src.workers import SttWorker


# --------------------------------------------------------------------- #
# Stubs                                                                 #
# --------------------------------------------------------------------- #


class _StubWS:
    """Stub for the WebSocket connection returned by `websockets.connect`."""

    def __init__(self) -> None:
        self.sent: list[bytes] = []
        self.closed = False
        self.outgoing: asyncio.Queue[str | bytes | None] = asyncio.Queue()

    async def send(self, data: bytes) -> None:
        self.sent.append(data)

    async def close(self) -> None:
        self.closed = True

    async def __aenter__(self) -> _StubWS:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    def __aiter__(self) -> _StubWS:
        return self

    async def __anext__(self) -> str | bytes:
        item = await self.outgoing.get()
        if item is None:
            raise StopAsyncIteration
        return item

    async def push_result(self, transcript: str, is_final: bool, speaker: int) -> None:
        await self.outgoing.put(
            json.dumps(
                {
                    "type": "Results",
                    "is_final": is_final,
                    "speech_final": is_final,
                    "channel": {
                        "alternatives": [
                            {
                                "transcript": transcript,
                                "confidence": 0.95,
                                "words": [
                                    {
                                        "word": "hello",
                                        "start": 0.0,
                                        "end": 0.5,
                                        "confidence": 0.95,
                                        "punctuated_word": "hello",
                                        "speaker": speaker,
                                    },
                                    {
                                        "word": "there",
                                        "start": 0.5,
                                        "end": 1.0,
                                        "confidence": 0.95,
                                        "punctuated_word": "there",
                                        "speaker": speaker,
                                    },
                                ],
                            }
                        ]
                    },
                }
            )
        )

    async def push_eof(self) -> None:
        await self.outgoing.put(None)


class _StubRegistry:
    """Records every WS the test setup creates; the test fires results into them."""

    instances: ClassVar[list[_StubWS]] = []

    def __init__(self) -> None:
        self.ws = _StubWS()
        self.__class__.instances.append(self.ws)


@pytest.fixture
def fake_websockets(monkeypatch: pytest.MonkeyPatch) -> type:
    _StubRegistry.instances = []

    @contextlib.asynccontextmanager
    async def stub_connect(*args: Any, **kwargs: Any) -> AsyncIterator[_StubWS]:
        reg = _StubRegistry()
        try:
            yield reg.ws
        finally:
            await reg.ws.close()

    monkeypatch.setattr("src.transcription.deepgram_stt.websockets.connect", stub_connect)
    return _StubRegistry


# --------------------------------------------------------------------- #
# Helpers                                                               #
# --------------------------------------------------------------------- #


def _make_silent_wav(seconds: float = 1.0) -> bytes:
    n = int(16_000 * seconds)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16_000)
        w.writeframes(b"\x00\x00" * n)
    return buf.getvalue()


def _wav_to_audio_chunks(wav_bytes: bytes, chunk_ms: int = 100) -> list[AudioChunk]:
    out: list[AudioChunk] = []
    for seq, (pcm, is_final) in enumerate(iter_pcm_chunks(wav_bytes, chunk_ms=chunk_ms)):
        out.append(
            AudioChunk(
                session_id="s1",
                speaker="SPEAKER_00",
                seq=seq,
                audio_b64=base64.b64encode(pcm).decode("ascii"),
                sample_rate=16_000,
                is_final=is_final,
            )
        )
    return out


# --------------------------------------------------------------------- #
# Tests                                                                 #
# --------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_wav_replay_end_to_end_through_real_pipeline(fake_websockets: type) -> None:
    """A 1-second silent WAV → broker → real SttWorker → transcript subscription,
    with `websockets.connect` replaced by a stub. Verifies the full wiring works
    end-to-end and that the resulting `speaker_role` is correctly classified
    by the `MockRoleMapper` once the per-session override is set."""
    broker = MemoryBroker()
    await broker.start()
    try:
        role_mapper = MockRoleMapper()
        role_mapper.set_practitioner_label("s1", "SPEAKER_00")

        stt = DeepgramSttService(api_key="test-key")
        stt_worker = SttWorker(broker, stt, role_mapper, "s1")
        stt_worker.start()
        await stt_worker.wait_ready()

        async with broker.subscribe(topic_transcript("s1")) as sub:
            chunks = _wav_to_audio_chunks(_make_silent_wav(1.0), chunk_ms=100)
            assert len(chunks) == 10
            assert chunks[-1].is_final

            async def fire_one_transcript() -> None:
                while not fake_websockets.instances:
                    await asyncio.sleep(0)
                ws = fake_websockets.instances[0]
                await ws.push_result("hello there", is_final=True, speaker=0)
                await ws.push_eof()

            fire_task = asyncio.create_task(fire_one_transcript())

            for chunk in chunks:
                await broker.publish("audio_stream.s1", chunk)

            received: TranscriptSegment | None = None
            while True:
                msg = await asyncio.wait_for(sub.get(), timeout=3.0)
                seg = (
                    TranscriptSegment.model_validate(msg)
                    if isinstance(msg, dict)
                    else msg
                )
                if seg.kind == "final":
                    received = seg
                    break

            await fire_task

        # Wait for the transcribe() generator to fully drain — only then
        # is the WS closed and the send task guaranteed to have pushed
        # every queued chunk. We re-iterate until the WS reports
        # closed, which happens after `async with` exits in the impl.
        ws = fake_websockets.instances[0]
        for _ in range(50):  # up to 5s
            if ws.closed:
                break
            await asyncio.sleep(0.1)

        assert received is not None
        assert received.speaker == "SPEAKER_00"
        assert received.speaker_role == SpeakerRole.PRACTITIONER
        assert received.text == "hello there"
        assert len(ws.sent) == 10
    finally:
        await stt_worker.stop()
        await broker.stop()
