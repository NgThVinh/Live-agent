"""Unit tests for DeepgramSttService — no network, `websockets.connect` mocked.

The point of these tests is to exercise the protocol-marshalling code
path of `DeepgramSttService.transcribe()` without ever talking to
Deepgram. We do that by replacing `websockets.connect` in the
`deepgram_stt` module with a stub that simulates a live WebSocket and
yields scripted `Results` JSON messages.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from src.schemas.audio import AudioChunk
from src.transcription.deepgram_stt import DeepgramSttService

# --------------------------------------------------------------------- #
# Stubs                                                                 #
# --------------------------------------------------------------------- #


class _StubWord:
    def __init__(self, word: str, start: float, end: float, speaker: int) -> None:
        self.word = word
        self.start = start
        self.end = end
        self.confidence = 0.95
        self.punctuated_word = word
        self.speaker = speaker


def _make_result_msg(transcript: str, is_final: bool, words: list[_StubWord]) -> str:
    """Build a JSON string that matches Deepgram's `Results` wire format."""
    return json.dumps(
        {
            "type": "Results",
            "channel_index": [0, 1],
            "duration": 0.0,
            "start": 0.0,
            "is_final": is_final,
            "speech_final": is_final,
            "from_finalize": False,
            "channel": {
                "alternatives": [
                    {
                        "transcript": transcript,
                        "confidence": 0.95,
                        "words": [
                            {
                                "word": w.word,
                                "start": w.start,
                                "end": w.end,
                                "confidence": w.confidence,
                                "punctuated_word": w.punctuated_word,
                                "speaker": w.speaker,
                            }
                            for w in words
                        ],
                    }
                ]
            },
        }
    )


class _StubWS:
    """Stub for the WebSocket connection returned by `websockets.connect`.

    The receiver loop in `transcribe()` does `async for raw in ws:` —
    it blocks on `__anext__` until the test calls `push_result()` to
    deliver a Deepgram `Results` JSON, or `push_eof()` to end the stream.
    """

    def __init__(self) -> None:
        self.sent: list[bytes] = []
        self.closed = False
        self.outgoing: asyncio.Queue[str | bytes | None] = asyncio.Queue()

    async def send(self, data: bytes) -> None:
        self.sent.append(data)

    async def close(self) -> None:
        self.closed = True

    def __aiter__(self) -> _StubWS:
        return self

    async def __anext__(self) -> str | bytes:
        item = await self.outgoing.get()
        if item is None:
            raise StopAsyncIteration
        return item

    async def push_result(self, transcript: str, is_final: bool, words: list[_StubWord]) -> None:
        await self.outgoing.put(_make_result_msg(transcript, is_final, words))

    async def push_eof(self) -> None:
        await self.outgoing.put(None)


def _make_capturing_connect(sentinel: list[_StubWS]):
    """Build a connect() replacement that records the stub WS in `sentinel`.

    The contextmanager's `__aexit__` closes the WS — that's how
    `transcribe()`'s `async with websockets.connect(...) as ws:`
    actually triggers `ws.close()` (since the WS is the value yielded
    from this contextmanager, and `__aexit__` runs on the
    contextmanager itself, not on the yielded value).
    """

    @contextlib.asynccontextmanager
    async def capturing_connect(*args: Any, **kwargs: Any) -> AsyncIterator[_StubWS]:
        ws = _StubWS()
        sentinel.append(ws)
        try:
            yield ws
        finally:
            await ws.close()

    return capturing_connect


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


def _words(*pairs: tuple[str, float, float, int]) -> list[_StubWord]:
    return [_StubWord(word, start, end, spk) for word, start, end, spk in pairs]


# --------------------------------------------------------------------- #
# Tests                                                                 #
# --------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_yields_partial_then_final_from_interim_callback() -> None:
    """One interim + one final from the server produces two segments with the right `kind`."""
    import src.transcription.deepgram_stt as ds_module

    stt = DeepgramSttService(api_key="test-key", interim=True)
    sentinel: list[_StubWS] = []
    old = ds_module.websockets.connect
    ds_module.websockets.connect = _make_capturing_connect(sentinel)
    try:

        async def driver() -> None:
            while not sentinel:
                await asyncio.sleep(0)
            ws = sentinel[0]
            await ws.push_result("hello", is_final=False, words=_words(("hello", 0.0, 0.5, 0)))
            await ws.push_result(
                "hello world", is_final=True, words=_words(("world", 0.5, 1.0, 0))
            )
            await ws.push_eof()

        driver_task = asyncio.create_task(driver())
        segments: list[Any] = []
        async for seg in stt.transcribe("s1", _audio_chunks(3)):
            segments.append(seg)
        await driver_task

        kinds = [s.kind for s in segments]
        assert "partial" in kinds
        assert "final" in kinds
        assert kinds.index("final") > kinds.index("partial")
    finally:
        ds_module.websockets.connect = old


@pytest.mark.asyncio
async def test_maps_word_speaker_to_speaker_nn_label() -> None:
    """Deepgram's per-word `speaker: int` is mapped to `SPEAKER_NN`."""
    import src.transcription.deepgram_stt as ds_module

    stt = DeepgramSttService(api_key="test-key")
    sentinel: list[_StubWS] = []
    old = ds_module.websockets.connect
    ds_module.websockets.connect = _make_capturing_connect(sentinel)
    try:

        async def driver() -> None:
            while not sentinel:
                await asyncio.sleep(0)
            ws = sentinel[0]
            words = _words(
                ("hi", 0.0, 0.2, 1),
                ("there", 0.2, 0.5, 1),
                ("how", 0.5, 0.7, 0),
                ("are", 0.7, 1.0, 1),
            )
            await ws.push_result("hi there how are", is_final=True, words=words)
            await ws.push_eof()

        driver_task = asyncio.create_task(driver())
        segments = [s async for s in stt.transcribe("s1", _audio_chunks(2))]
        await driver_task

        finals = [s for s in segments if s.kind == "final"]
        assert len(finals) == 1
        assert finals[0].speaker == "SPEAKER_01"
    finally:
        ds_module.websockets.connect = old


@pytest.mark.asyncio
async def test_segment_timestamps_use_word_start_end() -> None:
    """`start_ms` / `end_ms` come from the first/last word, rounded to ms."""
    import src.transcription.deepgram_stt as ds_module

    stt = DeepgramSttService(api_key="test-key")
    sentinel: list[_StubWS] = []
    old = ds_module.websockets.connect
    ds_module.websockets.connect = _make_capturing_connect(sentinel)
    try:

        async def driver() -> None:
            while not sentinel:
                await asyncio.sleep(0)
            ws = sentinel[0]
            words = _words(
                ("first", 0.123, 0.456, 0),
                ("second", 0.456, 0.789, 0),
            )
            await ws.push_result("first second", is_final=True, words=words)
            await ws.push_eof()

        driver_task = asyncio.create_task(driver())
        segments = [s async for s in stt.transcribe("s1", _audio_chunks(2))]
        await driver_task

        finals = [s for s in segments if s.kind == "final"]
        assert len(finals) == 1
        assert finals[0].start_ms == 123
        assert finals[0].end_ms == 789
    finally:
        ds_module.websockets.connect = old


@pytest.mark.asyncio
async def test_closes_websocket_in_finally_when_input_ends() -> None:
    """The WS is closed even when the chunk stream is exhausted cleanly."""
    import src.transcription.deepgram_stt as ds_module

    stt = DeepgramSttService(api_key="test-key")
    sentinel: list[_StubWS] = []
    old = ds_module.websockets.connect
    ds_module.websockets.connect = _make_capturing_connect(sentinel)
    try:

        async def consume() -> None:
            async for _ in stt.transcribe("s1", _audio_chunks(3)):
                pass

        await consume()
    finally:
        ds_module.websockets.connect = old

    assert sentinel
    assert sentinel[0].closed is True


@pytest.mark.asyncio
async def test_sends_decoded_audio_bytes() -> None:
    """Audio bytes are base64-decoded before being sent to `ws.send`."""
    import src.transcription.deepgram_stt as ds_module

    stt = DeepgramSttService(api_key="test-key")
    sentinel: list[_StubWS] = []
    old = ds_module.websockets.connect
    ds_module.websockets.connect = _make_capturing_connect(sentinel)
    try:

        async def consume() -> None:
            async for _ in stt.transcribe("s1", _audio_chunks(3)):
                pass

        await consume()
    finally:
        ds_module.websockets.connect = old

    ws = sentinel[0]
    assert ws.sent, "expected at least one send"
    for blob in ws.sent:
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
