"""Maps a Deepgram speaker_id + is_primary_speaker flag to a clinical
`SpeakerRole` for inclusion on emitted `TranscriptSegment`s.

Default mapping (the 3rd-Party Observer model — the scribe is a passive
listener, not a participant):

- primary speaker → PATIENT      (the subject of the encounter)
- non-primary     → PRACTITIONER (the live agent with the dashboard)
- unknown primary → OTHER        (we don't know yet)

Per-session overrides are honored when set, e.g. from the test-only
`POST /api/v1/test/set-speaker` endpoint.
"""

from __future__ import annotations

from src.schemas.transcript import SpeakerRole


class RoleResolver:
    """Stateless, thread-safe resolver with optional per-session overrides."""

    def __init__(self) -> None:
        # Overrides: {session_id: {speaker_id: SpeakerRole}}
        self._overrides: dict[str, dict[str, SpeakerRole]] = {}

    def set_override(
        self,
        session_id: str,
        speaker_id: str,
        role: SpeakerRole,
    ) -> None:
        self._overrides.setdefault(session_id, {})[speaker_id] = role

    def clear_override(self, session_id: str, speaker_id: str) -> None:
        if session_id in self._overrides:
            self._overrides[session_id].pop(speaker_id, None)
            if not self._overrides[session_id]:
                del self._overrides[session_id]

    def resolve(
        self,
        session_id: str,
        speaker_id: str | None,
        *,
        is_primary: bool | None,
    ) -> SpeakerRole:
        # Missing speaker_id (transient diarization gap) → OTHER conservatively
        if not speaker_id:
            return SpeakerRole.OTHER

        # Per-session override wins
        override = self._overrides.get(session_id, {}).get(speaker_id)
        if override is not None:
            return override

        # Default mapping
        if is_primary is None:
            return SpeakerRole.OTHER
        return SpeakerRole.PATIENT if is_primary else SpeakerRole.PRACTITIONER
