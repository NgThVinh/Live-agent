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


def test_factory_with_diarization_off_passes_false_to_deepgram(monkeypatch) -> None:
    """`DEEPGRAM_DIARIZATION=false` must propagate to the underlying
    Deepgram STT as `enable_diarization=False` so Deepgram doesn't
    bill for or perform speaker separation.

    Without this, the config flag would be ignored and Deepgram would
    keep returning speaker tags regardless of the user's preference.
    """
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setenv("DEEPGRAM_DIARIZATION", "false")
    monkeypatch.setenv("DEEPGRAM_PRIMARY_SPEAKER_DETECTION", "false")
    monkeypatch.setenv("DEEPGRAM_MODEL", "nova-3")
    monkeypatch.setenv("DEEPGRAM_LANGUAGE", "en")

    settings = Settings()
    stt = build_stt(settings)
    assert isinstance(stt, deepgram.STT)
    # The raw kwarg passed to the Deepgram plugin must reflect the
    # user's preference — this is the literal contract the feature
    # promises.
    assert stt._opts.enable_diarization is False
    # And the STT capability advertised by the plugin should drop to
    # False so downstream consumers (MultiSpeakerAdapter, role
    # resolver, UI role tags) know not to expect speaker tags.
    assert stt.capabilities.diarization is False


def test_factory_with_diarization_off_drops_multispeaker_wrapper(monkeypatch) -> None:
    """`DEEPGRAM_DIARIZATION=false` must short-circuit
    `PRIMARY_SPEAKER_DETECTION=true` and return the bare Deepgram STT.

    Reasoning: `MultiSpeakerAdapter` discriminates speakers based on
    `speaker_id` tags. Without diarization Deepgram emits no tags, so
    the adapter would have no signal to discriminate on. Wrapping
    anyway would just allocate extra buffers and silently no-op.
    """
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setenv("DEEPGRAM_DIARIZATION", "false")
    monkeypatch.setenv("DEEPGRAM_PRIMARY_SPEAKER_DETECTION", "true")  # noqa: E501 — explicit contradiction
    monkeypatch.setenv("DEEPGRAM_MODEL", "nova-3")
    monkeypatch.setenv("DEEPGRAM_LANGUAGE", "en")

    settings = Settings()
    stt = build_stt(settings)
    # Primary detection is REQUESTED but the factory must drop it
    # because DIARIZATION is off.
    assert not isinstance(stt, MultiSpeakerAdapter)
    assert isinstance(stt, deepgram.STT)


def test_factory_with_diarization_on_and_primary_on_wraps_as_before(monkeypatch) -> None:
    """Sanity check: the existing happy-path wiring (DIARIZATION=True,
    PRIMARY_SPEAKER_DETECTION=True) still produces a MultiSpeakerAdapter.
    Guards against a regression where the new condition accidentally
    inverted the wrap behaviour."""
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setenv("DEEPGRAM_DIARIZATION", "true")
    monkeypatch.setenv("DEEPGRAM_PRIMARY_SPEAKER_DETECTION", "true")
    monkeypatch.setenv("DEEPGRAM_MODEL", "nova-3")
    monkeypatch.setenv("DEEPGRAM_LANGUAGE", "en")

    settings = Settings()
    stt = build_stt(settings)
    assert isinstance(stt, MultiSpeakerAdapter)
    # And the underlying Deepgram still has diarization on.
    assert stt._stt._opts.enable_diarization is True
