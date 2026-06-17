"""Diarization + role mapping.

Two layers, kept separate so they can evolve independently:

  1. **Diarization** — "who is speaking right now?" The STT pipeline
     (Deepgram with `diarize=true`, AssemblyAI Universal-Streaming, or
     pyannote for self-hosted) emits a raw speaker label per word /
     segment. For the POC we get this for free from `MockSttService`'s
     scripted speakers.

  2. **Role mapping** — "what does that label *mean*?" Given a raw
     label like `SPEAKER_00` and (optionally) some history, decide
     whether this turn is the live agent (the practitioner with the
     dashboard), the patient, or someone else.

The architecture is a 3rd-Party Observer. The AI never speaks. The
"practitioner" is the human who has the UI and is co-working with the
scribe; the "patient" is the other party. Everything else is `other`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.schemas.transcript import SpeakerRole


@runtime_checkable
class RoleMapper(Protocol):
    """Map a raw diarization label to a semantic `SpeakerRole`.

    Implementations are pure (no I/O) so they can be called from the
    STT worker on every final segment without latency cost.
    """

    def map_role(self, session_id: str, speaker: str) -> SpeakerRole: ...
