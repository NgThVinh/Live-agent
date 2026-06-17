"""Unit tests for `GeminiSttService` with the Live API stubbed out.

We monkey-patch `src.transcription.gemini_stt.genai.Client` so no
network call is made. The stub session records every audio Blob it
receives and replays a scripted sequence of `LiveServerMessage`-shaped
objects (input_transcription deltas + a turn_complete) so we can assert
the partial/final segment mapping.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator
from typing import Any

import pytest

from src.schemas.audio import AudioChunk
from src.schemas.transcript import TranscriptSegment
from src.transcription.gemini_stt import GeminiSttService


# --------------------------------------------------------------------- #
# Stubs                                                                 #
# --------------------------------------------------------------------- #


class _Box:
    """Tiny attribute bag standing in for the genai pydantic types."""

    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


class _StubSession:
    def __init__(self, scripted: list[_Box]) -> None:
        self.sent_audio: list[bytes] = []
        self.stream_ended = False
        self._scripted = scripted

    async def send_realtime_input(
        self, *, audio: Any = None, audio_stream_end: bool | None = None, **_: Any
    ) -> None:
        if audio is not None:
            self.sent_audio.append(audio.data)
        if audio_stream_end:
            self.stream_ended = True

    async def receive(self) -> AsyncIterator[_Box]:
        for msg in self._scripted:
            await asyncio.sleep(0)
            yield msg

    async def __aenter__(self) -> "_StubSession":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None


class _StubLive:
    def __init__(self, session: _StubSession) -> None:
        self._session = session

    def connect(self, *, model: str, config: Any) -> _StubSession:
        return self._session


class _StubAio:
    def __init__(self, session: _StubSession) -> None:
        self.live = _StubLive(session)


class _StubClient:
    def __init__(self, session: _StubSession) -> None:
        self.aio = _StubAio(session)


def _server_msg(*, text: str | None = None, turn_complete: bool = False) -> _Box:
    it = _Box(text=text) if text is not None else None
    sc = _Box(input_transcription=it, turn_complete=turn_complete)
    return _Box(server_content=sc)


@pytest.fixture
def patch_client(monkeypatch: pytest.MonkeyPatch):
    """Return a factory that installs a stub client with a given script."""

    def _install(scripted: list[_Box]) -> _StubSession:
        session = _StubSession(scripted)
        monkeypatch.setattr(
            "src.transcription.gemini_stt.genai.Client",
            lambda **_: _StubClient(session),
        )
        return session

    return _install


async def _chunks(n: int) -> AsyncIterator[AudioChunk]:
    for i in range(n):
        # 100 ms of 16 kHz mono PCM16 = 3200 bytes.
        pcm = b"\x00\x00" * 1600
        yield AudioChunk(
            session_id="s1",
            speaker="MIC",
            seq=i,
            audio_b64=base64.b64encode(pcm).decode("ascii"),
            sample_rate=16000,
            is_final=(i == n - 1),
        )


# --------------------------------------------------------------------- #
# Tests                                                                 #
# --------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_emits_partial_then_final(patch_client) -> None:
    patch_client(
        [
            _server_msg(text="I have "),
            _server_msg(text="chest pain"),
            _server_msg(turn_complete=True),
        ]
    )
    stt = GeminiSttService(api_key="test-key")
    segs: list[TranscriptSegment] = []
    async for seg in stt.transcribe("s1", _chunks(3)):
        segs.append(seg)

    kinds = [s.kind for s in segs]
    assert kinds == ["partial", "partial", "final"]
    assert segs[0].text == "I have"
    assert segs[1].text == "I have chest pain"
    assert segs[-1].text == "I have chest pain"
    assert all(s.speaker == "SPEAKER_00" for s in segs)


@pytest.mark.asyncio
async def test_streams_decoded_audio_and_signals_end(patch_client) -> None:
    session = patch_client([_server_msg(turn_complete=True)])
    stt = GeminiSttService(api_key="test-key")
    async for _ in stt.transcribe("s1", _chunks(4)):
        pass
    # 4 chunks of 3200 bytes each were forwarded as raw PCM.
    assert len(session.sent_audio) == 4
    assert all(len(b) == 3200 for b in session.sent_audio)
    assert session.stream_ended is True


@pytest.mark.asyncio
async def test_empty_turn_complete_emits_nothing(patch_client) -> None:
    patch_client([_server_msg(turn_complete=True)])
    stt = GeminiSttService(api_key="test-key")
    segs = [seg async for seg in stt.transcribe("s1", _chunks(2))]
    assert segs == []


def test_rejects_empty_api_key() -> None:
    with pytest.raises(ValueError, match="non-empty api_key"):
        GeminiSttService(api_key="")


def test_rejects_non_16k_sample_rate() -> None:
    with pytest.raises(ValueError, match="16 kHz"):
        GeminiSttService(api_key="k", sample_rate=8000)
