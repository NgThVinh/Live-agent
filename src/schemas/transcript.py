"""Transcript segment schemas — what the STT worker publishes to `transcript.*`.

In the 3rd-Party Observer model the scribe does not know in advance who is
speaking. The audio source is a single mixed stream (ambient mic, recorded
call, etc.), the STT/diarization pipeline emits raw speaker labels like
`SPEAKER_00`, and a separate role mapper decides which label corresponds
to the live agent (practitioner) vs the patient vs others.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

# What kind of message is this on the transcript channel.
# `partial`: mid-utterance; the STT pipeline emits these as it streams
#            intermediate results; the `SpeakerTurnBuffer` consumes them
#            but never publishes them to the broker.
# `final`:  end of utterance; durable, used for memory + copilot.
# `None` / unset: the broker-path contract guarantees every published
#            segment is the final stitched turn for its
#            `(session_id, speaker)` window; the `kind` marker is
#            redundant on the broker and is preserved only as optional
#            in the schema for backward compat with the buffer's
#            internal use (discriminating partial vs final input) and
#            with test code that still emits `kind="partial"` segments
#            as input to the buffer.
SegmentKind = Literal["partial", "final"]


class SpeakerRole(str, Enum):
    """The semantic role of a speaker in the encounter.

    `PRACTITIONER` is the live agent with the dashboard — the doctor,
    nurse practitioner, etc. They are the consumer of the copilot's
    insights. The scribe is a passive observer, NOT a participant.

    `PATIENT` is the other party in the encounter (or a customer in a
    non-clinical deployment). They are the subject of the encounter.

    `OTHER` covers everyone else in the room or on the call — nurses,
    family members, interpreters, etc. They may provide useful context
    but are not the primary audience for insights.
    """

    PRACTITIONER = "practitioner"
    PATIENT = "patient"
    OTHER = "other"


class TranscriptSegment(BaseModel):
    """A single turn of transcribed speech."""

    session_id: str
    # Raw diarization label from the STT pipeline. Examples:
    #   - "SPEAKER_00"      (Deepgram, AssemblyAI, etc.)
    #   - "agent_01"        (channel-separated from a PBX)
    #   - "doctor", "nurse" (user-supplied)
    # The role mapper turns this into a `speaker_role`.
    speaker: str
    speaker_role: SpeakerRole = SpeakerRole.OTHER
    # `kind` is optional: the broker-path contract (after the
    # `SpeakerTurnBuffer` refactor) guarantees that every published
    # `TranscriptSegment` on `topic_transcript.*` is the final stitched
    # turn for its `(session_id, speaker)` window, so the `kind` marker
    # is redundant and is left unset. The field is preserved here
    # only for the buffer's internal use (discriminating partial vs
    # final input segments from any `SttService`) and for any test code
    # that still emits `kind="partial"` segments as input to the buffer.
    kind: SegmentKind | None = None
    text: str
    start_ms: int = Field(..., ge=0, description="Audio start time, ms since session start")
    end_ms: int = Field(..., ge=0, description="Audio end time, ms since session start")
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    produced_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
