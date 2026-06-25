"""Tests for LiveKit + Deepgram settings integration.

These tests verify the new LIVEKIT_* and DEEPGRAM_* env vars load into the
aggregated Settings object. They run without contacting any external service.
"""

from __future__ import annotations

import pytest


def test_livekit_settings_load_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_URL", "wss://test.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "APIkey123")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "APIsecret456")

    from src.config import Settings

    s = Settings()
    assert s.livekit.URL == "wss://test.livekit.cloud"
    assert s.livekit.API_KEY == "APIkey123"
    assert s.livekit.API_SECRET == "APIsecret456"


def test_livekit_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        monkeypatch.delenv(k, raising=False)
    from src.config import Settings

    s = Settings()
    assert s.livekit.URL.startswith("wss://")
    assert s.livekit.API_KEY == ""
    assert s.livekit.API_SECRET == ""


def test_deepgram_settings_load_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dgkey")
    monkeypatch.setenv("DEEPGRAM_MODEL", "nova-3")
    monkeypatch.setenv("DEEPGRAM_LANGUAGE", "en")
    monkeypatch.setenv("DEEPGRAM_PRIMARY_SPEAKER_DETECTION", "false")

    from src.config import Settings

    s = Settings()
    assert s.deepgram.API_KEY == "dgkey"
    assert s.deepgram.MODEL == "nova-3"
    assert s.deepgram.LANGUAGE == "en"
    assert s.deepgram.PRIMARY_SPEAKER_DETECTION is False


def test_deepgram_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in (
        "DEEPGRAM_API_KEY",
        "DEEPGRAM_MODEL",
        "DEEPGRAM_LANGUAGE",
        "DEEPGRAM_DIARIZATION",
        "DEEPGRAM_PRIMARY_SPEAKER_DETECTION",
        "DEEPGRAM_USE_VAD",
        "DEEPGRAM_INTERIM_DIARIZATION",
    ):
        monkeypatch.delenv(k, raising=False)
    from src.config import Settings

    s = Settings()
    # Default model is nova-3 — better speaker diarization than `-medical`,
    # which optimises for medical vocabulary (WER) over speaker separation.
    assert s.deepgram.MODEL == "nova-3"
    assert s.deepgram.LANGUAGE == "en"
    # Diarization is on by default — canonical two-speaker encounter
    # needs Deepgram's speaker tags for the role resolver.
    assert s.deepgram.DIARIZATION is True
    assert s.deepgram.PRIMARY_SPEAKER_DETECTION is True
    # Interim diarization is on by default — we want speaker_id on every
    # transcript so the role resolver can tag mid-utterance.
    assert s.deepgram.INTERIM_DIARIZATION is True
    # VAD is off by default — Deepgram's native END_OF_SPEECH is sufficient
    assert s.deepgram.USE_VAD is False


def test_deepgram_diarization_off_loads_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`DEEPGRAM_DIARIZATION=false` must round-trip through the
    settings object so the factory sees it. This is the primary entry
    point for the "disable diarization" feature."""
    monkeypatch.setenv("DEEPGRAM_DIARIZATION", "false")
    from src.config import Settings

    s = Settings()
    assert s.deepgram.DIARIZATION is False
