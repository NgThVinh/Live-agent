"""Tests for the role mapper (diarization layer)."""

from __future__ import annotations

import pytest

from src.diarization import MockRoleMapper
from src.schemas.transcript import SpeakerRole


def test_heuristic_speaker_00_is_other_by_default():
    """Raw Deepgram-style labels fall through to OTHER when no override
    is set — the live agent has to tell us who they are."""
    m = MockRoleMapper()
    assert m.map_role("s1", "SPEAKER_00") == SpeakerRole.OTHER
    assert m.map_role("s1", "SPEAKER_01") == SpeakerRole.OTHER


def test_heuristic_recognises_keyword_labels():
    """Labels containing role keywords (agent, doctor, patient, ...) are
    mapped without an explicit override. Useful for channel-separated
    sources where the channel already carries a semantic name."""
    m = MockRoleMapper()
    assert m.map_role("s1", "agent_01") == SpeakerRole.PRACTITIONER
    assert m.map_role("s1", "doctor") == SpeakerRole.PRACTITIONER
    assert m.map_role("s1", "Dr. Smith") == SpeakerRole.PRACTITIONER
    assert m.map_role("s1", "nurse_jane") == SpeakerRole.PRACTITIONER
    assert m.map_role("s1", "patient_42") == SpeakerRole.PATIENT
    assert m.map_role("s1", "customer_7") == SpeakerRole.PATIENT


def test_override_marks_practitioner_explicitly():
    """The user clicks 'I am SPEAKER_00' in the UI; the mapper then
    classifies SPEAKER_00 as the practitioner and every other label as
    the patient."""
    m = MockRoleMapper()
    m.set_practitioner_label("s1", "SPEAKER_00")
    assert m.map_role("s1", "SPEAKER_00") == SpeakerRole.PRACTITIONER
    assert m.map_role("s1", "SPEAKER_01") == SpeakerRole.PATIENT
    assert m.map_role("s1", "SPEAKER_02") == SpeakerRole.PATIENT


def test_override_is_per_session():
    m = MockRoleMapper()
    m.set_practitioner_label("s1", "SPEAKER_00")
    m.set_practitioner_label("s2", "SPEAKER_02")
    assert m.map_role("s1", "SPEAKER_00") == SpeakerRole.PRACTITIONER
    assert m.map_role("s1", "SPEAKER_02") == SpeakerRole.PATIENT
    assert m.map_role("s2", "SPEAKER_02") == SpeakerRole.PRACTITIONER
    assert m.map_role("s2", "SPEAKER_00") == SpeakerRole.PATIENT


def test_clearing_override_falls_back_to_heuristic():
    m = MockRoleMapper()
    m.set_practitioner_label("s1", "SPEAKER_00")
    assert m.map_role("s1", "SPEAKER_00") == SpeakerRole.PRACTITIONER
    m.clear_practitioner_label("s1")
    assert m.map_role("s1", "SPEAKER_00") == SpeakerRole.OTHER
    # keyword labels still work
    assert m.map_role("s1", "doctor") == SpeakerRole.PRACTITIONER
