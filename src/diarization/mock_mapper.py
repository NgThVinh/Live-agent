"""Heuristic role mapper — good enough for the POC and the demo UI.

Rules (in order):
  1. If an explicit `practitioner_label` is set for the session
     (e.g. the user clicked "I am SPEAKER_01" in the UI), that label
     maps to PRACTITIONER and every other observed label maps to
     PATIENT.
  2. Otherwise, fall back to keyword matching on the raw label:
       - contains "agent" / "doctor" / "dr" / "nurse" / "practitioner"
         → PRACTITIONER
       - contains "patient" / "customer" / "client"
         → PATIENT
       - everything else → OTHER

The fallback is intentionally lenient so the demo "just works" with
Deepgram-style labels (`SPEAKER_00`, `SPEAKER_01`, ...). For
production, swap in `DeepgramRoleMapper` which combines diarization
results with a per-session override.
"""

from __future__ import annotations

from src.diarization.service import RoleMapper
from src.schemas.transcript import SpeakerRole


class MockRoleMapper(RoleMapper):
    def __init__(self) -> None:
        # session_id -> raw label that the practitioner (live agent) speaks as
        self._overrides: dict[str, str] = {}

    def set_practitioner_label(self, session_id: str, raw_label: str) -> None:
        self._overrides[session_id] = raw_label

    def clear_practitioner_label(self, session_id: str) -> None:
        self._overrides.pop(session_id, None)

    def map_role(self, session_id: str, speaker: str) -> SpeakerRole:
        # 1) per-session override
        if session_id in self._overrides:
            if speaker == self._overrides[session_id]:
                return SpeakerRole.PRACTITIONER
            return SpeakerRole.PATIENT

        # 2) heuristic
        s = speaker.lower()
        if any(k in s for k in ("doctor", "dr_", "dr.", "practitioner")):
            return SpeakerRole.PRACTITIONER
        if any(k in s for k in ("agent", "nurse", "provider", "clinician")):
            return SpeakerRole.PRACTITIONER
        if any(k in s for k in ("patient", "customer", "client")):
            return SpeakerRole.PATIENT
        return SpeakerRole.OTHER
