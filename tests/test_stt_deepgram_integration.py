"""End-to-end integration test for the Deepgram STT path.

Drives a synthetic 1-second silent WAV through:

  WAV → ingress → STT worker → transcript topic → RoleMapper

with the real broker and the real `SttWorker`, but with
`AsyncDeepgramClient` monkey-patched so we never make a network call.
This catches:
  * the `wait_ready` race fix in the ingress
  * the speaker-label → `SpeakerRole` mapping via the `RoleMapper`
  * the wiring from `_wav.iter_pcm_chunks` through `AudioChunk` and
    into the connection's `send_media()`
"""

from __future__ import annotations

import asyncio
import base64
import io
import wave
from collections.abc import AsyncIterator
from typing import Any, ClassVar

import pytest
from deepgram.listen.v1.types.listen_v1results import ListenV1Results
from deepgram.listen.v1.types.listen_v1results_channel import ListenV1ResultsChannel
from deepgram.listen.v1.types.listen_v1results_channel_alternatives_item import (
    ListenV1ResultsChannelAlternativesItem,
)
from deepgram.listen.v1.types.listen_v1results_channel_alternatives_item_words_item import (
    ListenV1ResultsChannelAlternativesItemWordsItem,
)
from deepgram.listen.v1.types.listen_v1results_metadata import ListenV1ResultsMetadata
from deepgram.listen.v1.types.listen_v1results_metadata_model_info import (
    ListenV1ResultsMetadataModelInfo,
)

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


def _make_word(word: str, start: float, end: float, speaker: int) -> ListenV1ResultsChannelAlternativesItemWordsItem:
    return ListenV1ResultsChannelAlternativesItemWordsItem(
        word=word,
        start=start,
        end=end,
        confidence=0.95,
        punctuated_word=word,
        speaker=speaker,
    )


def _make_results_msg(transcript: str, is_final: bool, speaker: int) -> ListenV1Results:
    return ListenV1Results(
        type="Results",
        channel_index=[0, 1],
        duration=0.0,
        start=0.0,
        is_final=is_final,
        speech_final=is_final,
        from_finalize=False,
        channel=ListenV1ResultsChannel(
            alternatives=[
                ListenV1ResultsChannelAlternativesItem(
                    transcript=transcript,
                    confidence=0.95,
                    words=[
                        _make_word("hello", 0.0, 0.5, speaker),
                        _make_word("there", 0.5, 1.0, speaker),
                    ],
                )
            ]
        ),
        metadata=ListenV1ResultsMetadata(
            request_id="test-request",
            model_uuid="test-uuid",
            model_info=ListenV1ResultsMetadataModelInfo(
                name="nova-3",
                version="test",
                arch="test",
            ),
        ),
    )


class _StubConnection:
    """Stub for the `AsyncV1SocketClient` returned by `connect(...)`."""

    def __init__(self) -> None:
        self.sent: list[bytes] = []
        self.closed = False
        self.outgoing: asyncio.Queue[ListenV1Results | None] = asyncio.Queue()

    async def __aenter__(self) -> _StubConnection:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.closed = True

    async def send_media(self, data: bytes) -> None:
        self.sent.append(data)

    def __aiter__(self) -> _StubConnection:
        return self

    async def __anext__(self) -> ListenV1Results:
        item = await self.outgoing.get()
        if item is None:
            raise StopAsyncIteration
        return item

    async def push_result(self, transcript: str, is_final: bool, speaker: int) -> None:
        await self.outgoing.put(_make_results_msg(transcript, is_final, speaker))

    async def push_eof(self) -> None:
        await self.outgoing.put(None)


class _StubRegistry:
    """Records every WS the test setup creates; the test fires results into them."""

    instances: ClassVar[list[_StubConnection]] = []

    def __init__(self) -> None:
        self.conn = _StubConnection()
        self.__class__.instances.append(self.conn)


class _StubV1:
    def __init__(self, registry: _StubRegistry) -> None:
        self._registry = registry

    def connect(self, **_kwargs: Any) -> _StubConnection:
        return self._registry.conn


class _StubListen:
    def __init__(self, registry: _StubRegistry) -> None:
        self.v1 = _StubV1(registry)


class _StubAsyncDeepgramClient:
    """Drop-in replacement for `AsyncDeepgramClient`. The `listen`
    property yields a `_StubListen` that always hands back the single
    registry's connection."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._registry = _StubRegistry()
        self._listen = _StubListen(self._registry)

    @property
    def listen(self) -> _StubListen:
        return self._listen


@pytest.fixture
def fake_deepgram(monkeypatch: pytest.MonkeyPatch) -> type[_StubRegistry]:
    """Patch `AsyncDeepgramClient` and reset the registry."""
    _StubRegistry.instances = []
    monkeypatch.setattr(
        "src.transcription.deepgram_stt.AsyncDeepgramClient", _StubAsyncDeepgramClient
    )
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
async def test_wav_replay_end_to_end_through_real_pipeline(fake_deepgram: type[_StubRegistry]) -> None:
    """A 1-second silent WAV → broker → real SttWorker → transcript subscription,
    with `AsyncDeepgramClient` replaced by a stub. Verifies the full wiring works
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
                while not fake_deepgram.instances:
                    await asyncio.sleep(0)
                conn = fake_deepgram.instances[0]
                # Wait until every audio chunk has been forwarded by the
                # send loop — otherwise the receive loop exits via EOF
                # before the sender drains the broker queue, and the
                # `len(conn.sent) == 10` assertion below fails.
                for _ in range(100):  # up to 10s
                    if len(conn.sent) >= len(chunks):
                        break
                    await asyncio.sleep(0.1)
                await conn.push_result("hello there", is_final=True, speaker=0)
                await conn.push_eof()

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
        # is the connection closed and the send task guaranteed to have
        # pushed every queued chunk.
        conn = fake_deepgram.instances[0]
        for _ in range(50):  # up to 5s
            if conn.closed:
                break
            await asyncio.sleep(0.1)

        assert received is not None
        assert received.speaker == "SPEAKER_00"
        assert received.speaker_role == SpeakerRole.PRACTITIONER
        assert received.text == "hello there"
        assert len(conn.sent) == 10
    finally:
        await stt_worker.stop()
        await broker.stop()