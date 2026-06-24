"""Tests for `DeepgramInterimSTT`.

Two things to verify, neither of which needs Deepgram:

1. `_live_transcription_to_speech_data_with_interim_speaker` extracts
   `speaker_id` from interim results (the upstream plugin strips it).
2. `build_stt(..., INTERIM_DIARIZATION=true)` returns a `MultiSpeakerAdapter`
   wrapping a `DeepgramInterimSTT` — and `False` returns the upstream plugin.
"""

from __future__ import annotations

import asyncio

from livekit.agents.stt.multi_speaker_adapter import MultiSpeakerAdapter
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS
from livekit.plugins import deepgram

from src.config import Settings
from src.transcription.deepgram_interim import (
    DeepgramInterimSTT,
    InterimDiarizedSpeechStream,
    _live_transcription_to_speech_data_with_interim_speaker,
)
from src.transcription.factory import build_stt


def _run_with_session(fn):
    """Run `fn(aiohttp.ClientSession)` inside an asyncio loop.

    `aiohttp.ClientSession()` binds to the running loop, and pytest-asyncio
    doesn't hand every sync test its own loop. We follow the same pattern as
    `test_factory_accepts_http_session_for_outside_worker_use` in
    `test_stt_factory.py`.
    """
    import aiohttp

    async def _runner() -> object:
        async with aiohttp.ClientSession() as session:
            return await fn(session)

    return asyncio.run(_runner())


# --- 1. Helper function ----------------------------------------------------


def _fake_deepgram_alt(*, transcript: str, speakers: list[int]) -> dict:
    """Mimic one element of `data["channel"]["alternatives"]` from Deepgram."""
    return {
        "transcript": transcript,
        "confidence": 0.99,
        "words": [
            {"word": w, "start": i * 0.5, "end": i * 0.5 + 0.4, "speaker": s}
            for i, (w, s) in enumerate(
                zip(transcript.split(), speakers, strict=False)
            )
        ],
    }


def _fake_deepgram_results(
    *,
    transcript: str,
    speakers: list[int],
    is_final: bool,
    speech_final: bool,
) -> dict:
    return {
        "type": "Results",
        "is_final": is_final,
        "speech_final": speech_final,
        "metadata": {"request_id": "req-123"},
        "channel": {
            "alternatives": [_fake_deepgram_alt(transcript=transcript, speakers=speakers)]
        },
    }


def test_helper_extracts_speaker_on_final() -> None:
    """Sanity check: final results carry speaker_id (plugin already does this)."""
    data = _fake_deepgram_results(
        transcript="hello world",
        speakers=[0, 1],
        is_final=True,
        speech_final=True,
    )
    alts = _live_transcription_to_speech_data_with_interim_speaker(
        "en", data, is_final=True, start_time_offset=0.0
    )
    assert len(alts) == 1
    # Most-common speaker wins: 0 and 1 tied at 1 → "0" picked (Counter tie-break).
    assert alts[0].speaker_id == "S0"
    assert alts[0].text == "hello world"


def test_helper_extracts_speaker_on_interim() -> None:
    """Regression: plugin strips speaker on interim; we keep it."""
    data = _fake_deepgram_results(
        transcript="how are you",
        speakers=[1, 1, 1],
        is_final=False,
        speech_final=False,
    )
    alts = _live_transcription_to_speech_data_with_interim_speaker(
        "en", data, is_final=False, start_time_offset=0.0
    )
    assert len(alts) == 1
    assert alts[0].speaker_id == "S1", (
        "interim results must carry speaker_id so the role resolver can "
        "tag segments mid-utterance"
    )
    assert alts[0].text == "how are you"


def test_helper_returns_none_when_no_speaker_info() -> None:
    """If Deepgram hands us words without `speaker` keys, we get None — same
    behaviour as the plugin's final branch."""
    data = {
        "type": "Results",
        "is_final": False,
        "speech_final": False,
        "metadata": {"request_id": "req-456"},
        "channel": {
            "alternatives": [
                {
                    "transcript": "indistinct mumble",
                    "confidence": 0.5,
                    "words": [
                        {"word": "indistinct", "start": 0, "end": 0.4},
                        {"word": "mumble", "start": 0.5, "end": 0.9},
                    ],
                }
            ]
        },
    }
    alts = _live_transcription_to_speech_data_with_interim_speaker(
        "en", data, is_final=False, start_time_offset=0.0
    )
    assert alts[0].speaker_id is None


# --- 2. Factory wiring -----------------------------------------------------


def test_factory_with_interim_diarization_returns_interim_subclass(
    monkeypatch,
) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setenv("DEEPGRAM_MODEL", "nova-3")
    monkeypatch.setenv("DEEPGRAM_LANGUAGE", "en")
    monkeypatch.setenv("DEEPGRAM_PRIMARY_SPEAKER_DETECTION", "true")
    monkeypatch.setenv("DEEPGRAM_INTERIM_DIARIZATION", "true")

    async def _check(session) -> None:
        stt = build_stt(Settings(), http_session=session)
        # PRIMARY_SPEAKER_DETECTION=true wraps with MultiSpeakerAdapter.
        assert isinstance(stt, MultiSpeakerAdapter)
        inner = stt._stt  # MultiSpeakerAdapter stores the wrapped STT on _stt
        assert isinstance(inner, DeepgramInterimSTT)

    _run_with_session(_check)


def test_factory_without_interim_diarization_returns_upstream_plugin(
    monkeypatch,
) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setenv("DEEPGRAM_MODEL", "nova-3")
    monkeypatch.setenv("DEEPGRAM_LANGUAGE", "en")
    monkeypatch.setenv("DEEPGRAM_PRIMARY_SPEAKER_DETECTION", "true")
    monkeypatch.setenv("DEEPGRAM_INTERIM_DIARIZATION", "false")

    async def _check(session) -> None:
        stt = build_stt(Settings(), http_session=session)
        inner = stt._stt
        # Falls back to upstream Deepgram STT — exactly the previous behaviour.
        assert isinstance(inner, deepgram.STT)
        assert not isinstance(inner, DeepgramInterimSTT)

    _run_with_session(_check)


def test_stream_returns_interim_diarized_stream_class(monkeypatch) -> None:
    """`DeepgramInterimSTT.stream()` must return our SpeechStream subclass —
    otherwise the override is a no-op."""
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setenv("DEEPGRAM_MODEL", "nova-3")
    monkeypatch.setenv("DEEPGRAM_LANGUAGE", "en")
    monkeypatch.setenv("DEEPGRAM_INTERIM_DIARIZATION", "true")

    async def _check(session) -> None:
        stt = DeepgramInterimSTT(
            model="nova-3",
            language="en",
            enable_diarization=True,
            http_session=session,
        )
        stream = stt.stream(conn_options=DEFAULT_API_CONNECT_OPTIONS)
        assert isinstance(stream, InterimDiarizedSpeechStream)

    _run_with_session(_check)


# --- 3. End-to-end on raw JSON (no WebSocket) ------------------------------


def test_interim_event_emits_speaker_id(monkeypatch) -> None:
    """Drive `_process_stream_event` with raw Deepgram JSON, assert the
    resulting INTERIM_TRANSCRIPT carries `speaker_id`."""
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setenv("DEEPGRAM_MODEL", "nova-3")
    monkeypatch.setenv("DEEPGRAM_LANGUAGE", "en")

    async def _check(session) -> None:
        stt = DeepgramInterimSTT(
            model="nova-3",
            language="en",
            enable_diarization=True,
            http_session=session,
        )
        stream = stt.stream(conn_options=DEFAULT_API_CONNECT_OPTIONS)
        try:
            # `_process_stream_event` doesn't touch the network — it only
            # mutates the in-memory event channel.
            interim_data = _fake_deepgram_results(
                transcript="blood pressure is one twenty over eighty",
                speakers=[0, 0, 0, 1, 1, 1, 1],
                is_final=False,
                speech_final=False,
            )
            stream._process_stream_event(interim_data)

            events: list = []
            while not stream._event_ch.empty():
                events.append(stream._event_ch.recv_nowait())
            interim_events = [
                e for e in events if e.type.name == "INTERIM_TRANSCRIPT"
            ]
            assert interim_events, f"expected an INTERIM_TRANSCRIPT, got: {events}"
            sd = interim_events[0].alternatives[0]
            assert sd.speaker_id == "S1", (
                f"expected S1 (the dominant speaker across interim words), got {sd.speaker_id}"
            )
        finally:
            # Cancel the background `_main_task` so the session doesn't
            # leak past `async with aiohttp.ClientSession()` and emit a
            # "Session is closed" RuntimeError after the test returns.
            await stream.aclose()

    _run_with_session(_check)