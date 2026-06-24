"""Tests for RoleResolver — maps Deepgram speaker_id + is_primary_speaker
to a clinical SpeakerRole (PRACTITIONER / PATIENT / OTHER).

The default mapping is:
- primary speaker → PATIENT  (the subject of the encounter)
- non-primary speaker → PRACTITIONER  (the live agent with the dashboard)
- unknown / no primary → OTHER

Per-session overrides are set via `set_override()` and win over the default.
"""

from __future__ import annotations

from src.schemas.transcript import SpeakerRole
from src.transcription.role_resolver import RoleResolver


def test_primary_speaker_defaults_to_patient() -> None:
    r = RoleResolver()
    assert r.resolve("s1", "SPEAKER_00", is_primary=True) == SpeakerRole.PATIENT


def test_non_primary_speaker_defaults_to_practitioner() -> None:
    r = RoleResolver()
    assert r.resolve("s1", "SPEAKER_01", is_primary=False) == SpeakerRole.PRACTITIONER


def test_unknown_primary_defaults_to_other() -> None:
    r = RoleResolver()
    # is_primary=None means we don't know yet — conservatively call them OTHER
    assert r.resolve("s1", "SPEAKER_00", is_primary=None) == SpeakerRole.OTHER


def test_override_wins_over_default() -> None:
    r = RoleResolver()
    r.set_override("s1", "SPEAKER_00", SpeakerRole.PRACTITIONER)
    # Even though SPEAKER_00 is primary, the override flips it
    assert r.resolve("s1", "SPEAKER_00", is_primary=True) == SpeakerRole.PRACTITIONER


def test_override_is_per_session() -> None:
    r = RoleResolver()
    r.set_override("s1", "SPEAKER_00", SpeakerRole.PRACTITIONER)
    # s2 has no override — falls back to default
    assert r.resolve("s2", "SPEAKER_00", is_primary=True) == SpeakerRole.PATIENT


def test_clear_override_restores_default() -> None:
    r = RoleResolver()
    r.set_override("s1", "SPEAKER_00", SpeakerRole.PRACTITIONER)
    r.clear_override("s1", "SPEAKER_00")
    assert r.resolve("s1", "SPEAKER_00", is_primary=True) == SpeakerRole.PATIENT


def test_override_with_missing_speaker_id_returns_other() -> None:
    r = RoleResolver()
    # Speaker diarization can briefly emit empty speaker_id; treat as OTHER
    assert r.resolve("s1", None, is_primary=True) == SpeakerRole.OTHER
