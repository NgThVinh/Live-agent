"""Tests for the STT factory.

The factory composes Deepgram's Nova-3 STT with `MultiSpeakerAdapter` when
`PRIMARY_SPEAKER_DETECTION=true`. When false, the bare Deepgram STT is
returned. This test verifies both shapes without contacting Deepgram.
"""

from __future__ import annotations

from livekit.agents.stt import STT
from livekit.agents.stt.multi_speaker_adapter import MultiSpeakerAdapter
from livekit.plugins import deepgram

from src.config import Settings
from src.transcription.factory import build_stt


def test_factory_with_primary_speaker_returns_multispeaker(monkeypatch) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setenv("DEEPGRAM_PRIMARY_SPEAKER_DETECTION", "true")
    monkeypatch.setenv("DEEPGRAM_MODEL", "nova-3-medical")
    monkeypatch.setenv("DEEPGRAM_LANGUAGE", "en")

    settings = Settings()
    stt = build_stt(settings)
    # The top-level STT must always be a STT (or subclass thereof)
    assert isinstance(stt, STT)
    # With primary detection on, we get the MultiSpeakerAdapter
    assert isinstance(stt, MultiSpeakerAdapter)
    # Verify the adapter preserves diarization capability (it inherits from
    # the wrapped Deepgram STT)
    assert stt.capabilities.diarization is True


def test_factory_without_primary_speaker_returns_raw_deepgram(monkeypatch) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setenv("DEEPGRAM_PRIMARY_SPEAKER_DETECTION", "false")
    monkeypatch.setenv("DEEPGRAM_MODEL", "nova-3")
    monkeypatch.setenv("DEEPGRAM_LANGUAGE", "en")

    settings = Settings()
    stt = build_stt(settings)
    assert isinstance(stt, deepgram.STT)
    # NOT wrapped
    assert not isinstance(stt, MultiSpeakerAdapter)
    assert stt.capabilities.diarization is True


def test_factory_accepts_http_session_for_outside_worker_use(monkeypatch) -> None:
    """Regression for the http-context crash.

    The Deepgram plugin's `_ensure_session()` calls
    `livekit.agents.utils.http_context.http_session()`, which only works
    inside an agent-worker job context. We don't run the worker — we
    drive STT.stream() from FastAPI. The supported escape hatch is to
    pass our own aiohttp.ClientSession at plugin construction; the
    factory must thread it through.

    Without this, the very first `stt.stream()` call raises
    `RuntimeError: Attempted to use an http session outside of a job
    context`.
    """
    import aiohttp

    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setenv("DEEPGRAM_PRIMARY_SPEAKER_DETECTION", "false")
    monkeypatch.setenv("DEEPGRAM_MODEL", "nova-3")
    monkeypatch.setenv("DEEPGRAM_LANGUAGE", "en")

    settings = Settings()
    # aiohttp.ClientSession() needs a running event loop. pytest-asyncio
    # provides one for async tests; we mirror that by creating the
    # session inside an `asyncio.run` call rather than at module scope.
    import asyncio

    async def _check() -> None:
        async with aiohttp.ClientSession() as session:
            stt = build_stt(settings, http_session=session)
            inner = stt._stt if isinstance(stt, MultiSpeakerAdapter) else stt
            assert inner._session is session

    asyncio.run(_check())
