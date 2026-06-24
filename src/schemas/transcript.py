"""Transcript segment schemas — what the STT worker publishes to `transcript.*`.

In the 3rd-Party Observer model the scribe does not know in advance who is
speaking. The audio source is a single mixed stream (ambient mic, recorded
call, etc.), the STT/diarization pipeline emits raw speaker labels like
`SPEAKER_00`, and that label is published verbatim on `TranscriptSegment.speaker`.
A separate role mapper will be reintroduced later — for now we just show
the raw label.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

# `partial` / `final` — see `event_adapter.py` for the publish contract.
# The broker-path contract guarantees every published segment on
# `topic_transcript.*` is the final stitched turn for its
# `(session_id, speaker)` window, so the `kind` marker is redundant on the
# broker. It is preserved here only for backward compat with the
# `SpeakerTurnBuffer`'s internal use (discriminating partial vs final
# input) and with test code that still emits `kind="partial"` segments as
# input to the buffer.
SegmentKind = Literal["partial", "final"]


class TranscriptSegment(BaseModel):
    """A single turn of transcribed speech."""

    session_id: str
    # Raw diarization label from the STT pipeline. Examples:
    #   - "SPEAKER_00"      (Deepgram, AssemblyAI, etc.)
    #   - "agent_01"        (channel-separated from a PBX)
    #   - "doctor", "nurse" (user-supplied)
    # A future role mapper will derive a semantic role from this; today
    # we surface the raw label only.
    speaker: str
    kind: SegmentKind | None = None
    text: str
    start_ms: int = Field(..., ge=0, description="Audio start time, ms since session start")
    end_ms: int = Field(..., ge=0, description="Audio end time, ms since session start")
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    produced_at: datetime = Field(default_factory=lambda: datetime.now(UTC))