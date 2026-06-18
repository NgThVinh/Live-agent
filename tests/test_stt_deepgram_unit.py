"""Unit tests for DeepgramSttService — no network, `AsyncDeepgramClient` mocked.

The point of these tests is to exercise the protocol-marshalling code
path of `DeepgramSttService.transcribe()` without ever talking to
Deepgram. We do that by replacing `AsyncDeepgramClient` in the
`deepgram_stt` module with a stub whose `.listen.v1.connect(...)`
context-manager yields a stub connection that simulates the SDK's
async iterator over `ListenV1Results` Pydantic objects.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator
from typing import Any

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

from src.schemas.audio import AudioChunk
from src.transcription.deepgram_stt import DeepgramSttService


# --------------------------------------------------------------------- #
# Stubs                                                                 #
# --------------------------------------------------------------------- #


def _make_word(
    word: str, start: float, end: float, speaker: int
) -> ListenV1ResultsChannelAlternativesItemWordsItem:
    return ListenV1ResultsChannelAlternativesItemWordsItem(
        word=word,
        start=start,
        end=end,
        confidence=0.95,
        punctuated_word=word,
        speaker=speaker,
    )


def _make_result_msg(
    transcript: str, is_final: bool, words: list[ListenV1ResultsChannelAlternativesItemWordsItem]
) -> ListenV1Results:
    """Build a Pydantic `ListenV1Results` matching Deepgram's wire shape."""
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
                    words=list(words),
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
    """Stub for the `AsyncV1SocketClient` returned by `connect(...)`.

    Implements the surface area `DeepgramSttService.transcribe()` uses:

    * `__aenter__` / `__aexit__` for the `async with` context-manager.
    * `send_media(bytes)` (async, since `AsyncV1SocketClient.send_media`
      is async) records to `self.sent`.
    * `__aiter__` / `__anext__` drain the `outgoing` queue, yielding
      Pydantic `ListenV1Results` objects. `push_result()` enqueues one,
      `push_eof()` enqueues `None` to terminate the iteration.

    The test that asserts the WS is closed on input end checks
    `self.closed`, which `__aexit__` flips to `True`.
    """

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

    async def push_result(
        self,
        transcript: str,
        is_final: bool,
        words: list[ListenV1ResultsChannelAlternativesItemWordsItem],
    ) -> None:
        await self.outgoing.put(_make_result_msg(transcript, is_final, words))

    async def push_eof(self) -> None:
        await self.outgoing.put(None)


class _StubAsyncDeepgramClient:
    """Drop-in replacement for `AsyncDeepgramClient` whose
    `.listen.v1.connect(...)` returns an `_StubConnection`.

    Mirrors the real SDK where `listen` is a `@property` that returns
    a single shared `AsyncListenClient` instance per client — accessing
    `client.listen` (no call) must yield the listen client, not the
    bound method object.
    """

    instances: list[_StubConnection] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._instance = _StubConnection()
        type(self).instances.append(self._instance)
        self._listen = _StubListen(self._instance)

    @property
    def listen(self) -> _StubListen:
        return self._listen


class _StubListen:
    def __init__(self, conn: _StubConnection) -> None:
        self.v1 = _StubV1(conn)


class _StubV1:
    def __init__(self, conn: _StubConnection) -> None:
        self._conn = conn

    def connect(self, **_kwargs: Any) -> _StubConnection:
        return self._conn


# --------------------------------------------------------------------- #
# Helpers                                                               #
# --------------------------------------------------------------------- #


def _audio_chunks(n: int = 5) -> AsyncIterator[AudioChunk]:
    """Five 100 ms audio chunks, last one `is_final`."""

    async def gen() -> AsyncIterator[AudioChunk]:
        for i in range(n):
            yield AudioChunk(
                session_id="s1",
                speaker="SPEAKER_00",
                seq=i,
                audio_b64=base64.b64encode(b"\x00\x01" * 1600).decode("ascii"),
                sample_rate=16000,
                is_final=(i == n - 1),
            )

    return gen()


def _words(*pairs: tuple[str, float, float, int]) -> list[ListenV1ResultsChannelAlternativesItemWordsItem]:
    return [_make_word(word, start, end, spk) for word, start, end, spk in pairs]


# --------------------------------------------------------------------- #
# Tests                                                                 #
# --------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_yields_partial_then_final_from_interim_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    """One interim + one final from the server produces two segments with the right `kind`."""
    import src.transcription.deepgram_stt as ds_module

    _StubAsyncDeepgramClient.instances = []
    monkeypatch.setattr(ds_module, "AsyncDeepgramClient", _StubAsyncDeepgramClient)

    stt = DeepgramSttService(api_key="test-key", interim=True)

    async def driver() -> None:
        # Wait for the service to open its connection
        while not _StubAsyncDeepgramClient.instances:
            await asyncio.sleep(0)
        conn = _StubAsyncDeepgramClient.instances[0]
        await conn.push_result("hello", is_final=False, words=_words(("hello", 0.0, 0.5, 0)))
        await conn.push_result(
            "hello world", is_final=True, words=_words(("world", 0.5, 1.0, 0))
        )
        await conn.push_eof()

    driver_task = asyncio.create_task(driver())
    segments: list[Any] = []
    async for seg in stt.transcribe("s1", _audio_chunks(3)):
        segments.append(seg)
    await driver_task

    kinds = [s.kind for s in segments]
    assert "partial" in kinds
    assert "final" in kinds
    assert kinds.index("final") > kinds.index("partial")


@pytest.mark.asyncio
async def test_maps_word_speaker_to_speaker_nn_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deepgram's per-word `speaker: int` is mapped to `SPEAKER_NN`."""
    import src.transcription.deepgram_stt as ds_module

    _StubAsyncDeepgramClient.instances = []
    monkeypatch.setattr(ds_module, "AsyncDeepgramClient", _StubAsyncDeepgramClient)

    stt = DeepgramSttService(api_key="test-key")

    async def driver() -> None:
        while not _StubAsyncDeepgramClient.instances:
            await asyncio.sleep(0)
        conn = _StubAsyncDeepgramClient.instances[0]
        words = _words(
            ("hi", 0.0, 0.2, 1),
            ("there", 0.2, 0.5, 1),
            ("how", 0.5, 0.7, 0),
            ("are", 0.7, 1.0, 1),
        )
        await conn.push_result("hi there how are", is_final=True, words=words)
        await conn.push_eof()

    driver_task = asyncio.create_task(driver())
    segments = [s async for s in stt.transcribe("s1", _audio_chunks(2))]
    await driver_task

    finals = [s for s in segments if s.kind == "final"]
    assert len(finals) == 1
    assert finals[0].speaker == "SPEAKER_01"


@pytest.mark.asyncio
async def test_segment_timestamps_use_word_start_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """`start_ms` / `end_ms` come from the first/last word, rounded to ms."""
    import src.transcription.deepgram_stt as ds_module

    _StubAsyncDeepgramClient.instances = []
    monkeypatch.setattr(ds_module, "AsyncDeepgramClient", _StubAsyncDeepgramClient)

    stt = DeepgramSttService(api_key="test-key")

    async def driver() -> None:
        while not _StubAsyncDeepgramClient.instances:
            await asyncio.sleep(0)
        conn = _StubAsyncDeepgramClient.instances[0]
        words = _words(
            ("first", 0.123, 0.456, 0),
            ("second", 0.456, 0.789, 0),
        )
        await conn.push_result("first second", is_final=True, words=words)
        await conn.push_eof()

    driver_task = asyncio.create_task(driver())
    segments = [s async for s in stt.transcribe("s1", _audio_chunks(2))]
    await driver_task

    finals = [s for s in segments if s.kind == "final"]
    assert len(finals) == 1
    assert finals[0].start_ms == 123
    assert finals[0].end_ms == 789


@pytest.mark.asyncio
async def test_closes_websocket_in_finally_when_input_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """The WS is closed even when the chunk stream is exhausted cleanly."""
    import src.transcription.deepgram_stt as ds_module

    _StubAsyncDeepgramClient.instances = []
    monkeypatch.setattr(ds_module, "AsyncDeepgramClient", _StubAsyncDeepgramClient)

    stt = DeepgramSttService(api_key="test-key")

    async def driver() -> None:
        # Wait for the WS to open, then push EOF so the receive loop
        # terminates cleanly. (No `Results` messages — we're only
        # asserting on close behavior.)
        while not _StubAsyncDeepgramClient.instances:
            await asyncio.sleep(0)
        await _StubAsyncDeepgramClient.instances[0].push_eof()

    driver_task = asyncio.create_task(driver())

    async def consume() -> None:
        async for _ in stt.transcribe("s1", _audio_chunks(3)):
            pass

    await consume()
    await driver_task

    assert _StubAsyncDeepgramClient.instances
    assert _StubAsyncDeepgramClient.instances[0].closed is True


@pytest.mark.asyncio
async def test_sends_decoded_audio_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audio bytes are base64-decoded before being sent to `send_media`."""
    import src.transcription.deepgram_stt as ds_module

    _StubAsyncDeepgramClient.instances = []
    monkeypatch.setattr(ds_module, "AsyncDeepgramClient", _StubAsyncDeepgramClient)

    stt = DeepgramSttService(api_key="test-key")

    async def driver() -> None:
        while not _StubAsyncDeepgramClient.instances:
            await asyncio.sleep(0)
        await _StubAsyncDeepgramClient.instances[0].push_eof()

    driver_task = asyncio.create_task(driver())

    async def consume() -> None:
        async for _ in stt.transcribe("s1", _audio_chunks(3)):
            pass

    await consume()
    await driver_task

    conn = _StubAsyncDeepgramClient.instances[0]
    assert conn.sent, "expected at least one send"
    for blob in conn.sent:
        assert isinstance(blob, bytes)
        assert len(blob) == 3200


def test_rejects_empty_api_key() -> None:
    with pytest.raises(ValueError, match="non-empty api_key"):
        DeepgramSttService(api_key="")
    with pytest.raises(ValueError, match="non-empty api_key"):
        DeepgramSttService(api_key="   ")


def test_rejects_non_pcm16k_audio() -> None:
    """`DeepgramSttService.__init__` rejects non-linear16 16 kHz mono configs."""
    with pytest.raises(ValueError, match="linear16 16 kHz mono"):
        DeepgramSttService(api_key="test-key", sample_rate=44100)
    with pytest.raises(ValueError, match="linear16 16 kHz mono"):
        DeepgramSttService(api_key="test-key", encoding="mp3")
    with pytest.raises(ValueError, match="linear16 16 kHz mono"):
        DeepgramSttService(api_key="test-key", channels=2)