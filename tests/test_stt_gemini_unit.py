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


@pytest.fixture
def patch_client_multi(monkeypatch: pytest.MonkeyPatch):
    """Return a factory that installs a stub client whose `live.connect()`
    returns a FRESH `_StubSession` on every call. Each session gets its
    own scripted message sequence. This is the fixture that lets us
    exercise the multi-turn reopen loop in `transcribe()`.
    """

    def _install(per_session: list[list[_Box]]) -> list[_StubSession]:
        sessions: list[_StubSession] = []
        call_idx = {"n": 0}

        def _client_factory(**_: Any) -> _StubClient:
            idx = call_idx["n"]
            call_idx["n"] += 1
            scripted = per_session[min(idx, len(per_session) - 1)]
            sess = _StubSession(scripted)
            sessions.append(sess)
            return _StubClient(sess)

        monkeypatch.setattr(
            "src.transcription.gemini_stt.genai.Client",
            _client_factory,
        )
        return sessions

    return _install


async def _infinite_chunks_with_finals(period: int = 3) -> AsyncIterator[AudioChunk]:
    """Yield audio chunks forever, marking every Nth one as `is_final`.

    Models a live mic that never stops: the upstream caller decides when
    to stop iterating. Combined with `patch_client_multi`, this lets us
    prove that `transcribe()` reopens the Gemini session on every
    `turn_complete` instead of exiting after the first turn.
    """
    i = 0
    while True:
        yield AudioChunk(
            session_id="s1",
            speaker="MIC",
            seq=i,
            audio_b64=base64.b64encode(b"\x00\x00" * 1600).decode("ascii"),
            sample_rate=16_000,
            is_final=(i % period == period - 1),
        )
        i += 1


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


class _GatedChunks:
    """A controllable async iterator of `AudioChunk`s.

    The sender task pulls one chunk per `await get()`. If the buffer is
    empty, it blocks until `release()` is called. This lets the test
    drive multi-turn scenarios without the sender racing ahead of the
    receive loop.
    """

    def __init__(self) -> None:
        self._items: asyncio.Queue[AudioChunk] = asyncio.Queue()
        self._closed = False

    def feed(self, n: int, *, is_final_on_last: bool) -> None:
        for i in range(n):
            chunk = AudioChunk(
                session_id="s1",
                speaker="MIC",
                seq=self._items.qsize() + i,
                audio_b64=base64.b64encode(b"\x00\x00" * 1600).decode("ascii"),
                sample_rate=16_000,
                is_final=(is_final_on_last and i == n - 1),
            )
            self._items.put_nowait(chunk)

    def close(self) -> None:
        self._closed = True
        # Sentinel to unblock the sender if it's waiting.
        self._items.put_nowait(None)  # type: ignore[arg-type]

    def __aiter__(self) -> "_GatedChunks":
        return self

    async def __anext__(self) -> AudioChunk:
        if self._closed and self._items.empty():
            raise StopAsyncIteration
        item = await self._items.get()
        if item is None:
            raise StopAsyncIteration
        return item


@pytest.mark.asyncio
async def test_reopens_session_after_turn_complete(
    patch_client_multi: Any,
) -> None:
    """Regression: the genai SDK's `receive()` BREAKS out of its loop
    after the first `turn_complete`. Our `transcribe()` used to inherit
    that single-shot behavior, so the very first `Summary` card on the
    live feed coincided with the SttWorker dying — and the user's
    second `Start Listening` click produced no transcripts because
    `ensure_stt_for` happily handed back a dead worker.

    The fix wraps the session in a reopen loop. Verify that two
    consecutive `turn_complete` events produce TWO finals from TWO
    separate `connect()` calls.
    """
    sessions = patch_client_multi(
        [
            # First session: one turn ending in turn_complete.
            [
                _server_msg(text="I have "),
                _server_msg(text="chest pain"),
                _server_msg(turn_complete=True),
            ],
            # Second session: another full turn.
            [
                _server_msg(text="And I "),
                _server_msg(text="feel short of breath"),
                _server_msg(turn_complete=True),
            ],
        ]
    )
    stt = GeminiSttService(api_key="test-key")
    segs: list[TranscriptSegment] = []
    gated = _GatedChunks()
    # Feed exactly 3 chunks for turn 1 (the 3rd has is_final=True).
    gated.feed(n=3, is_final_on_last=True)

    async def _drive() -> None:
        async for seg in stt.transcribe("s1", gated):
            segs.append(seg)
            if sum(1 for s in segs if s.kind == "final") == 1:
                # First turn done; release the next 3 chunks for turn 2.
                # Yield to the event loop so transcribe() can process
                # them on its own clock.
                await asyncio.sleep(0)
                gated.feed(n=3, is_final_on_last=True)
            elif sum(1 for s in segs if s.kind == "final") == 2:
                # Got both finals; signal "no more audio" so the send
                # loop terminates and transcribe() returns cleanly.
                gated.close()
                return

    # Give the drive coroutine up to 5s to complete.
    await asyncio.wait_for(_drive(), timeout=5.0)

    finals = [s for s in segs if s.kind == "final"]
    assert len(finals) == 2, f"expected 2 finals (one per turn), got {len(finals)}"
    assert finals[0].text == "I have chest pain"
    assert finals[1].text == "And I feel short of breath"
    # Two sessions were opened: one per turn.
    assert len(sessions) == 2, (
        f"expected transcribe() to call live.connect() twice, got {len(sessions)}"
    )


@pytest.mark.asyncio
async def test_exits_when_chunks_iterator_ends(
    patch_client_multi: Any,
) -> None:
    """The reopen loop must ALSO terminate cleanly when the upstream
    `chunks` iterator is exhausted — otherwise the unit tests above
    (and any consumer that pushes a finite set of audio chunks) would
    hang forever after their first turn.
    """
    # Only one session scripted; the test must NOT trigger a second
    # connect() because the chunks iterator runs out first.
    sessions = patch_client_multi(
        [[_server_msg(text="hi"), _server_msg(turn_complete=True)]]
    )
    stt = GeminiSttService(api_key="test-key")
    segs: list[TranscriptSegment] = []
    # 3 chunks: 1 partial, 1 final, then iterator ends.
    async for seg in stt.transcribe("s1", _chunks(3)):
        segs.append(seg)
    assert len(sessions) == 1
    assert any(s.kind == "final" for s in segs)
