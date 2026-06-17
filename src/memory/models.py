"""Memory tier data models. Three tiers per the design doc."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from src.schemas.transcript import SpeakerRole, TranscriptSegment

Tier = Literal["short", "mid", "long"]


class ShortTermTurn(BaseModel):
    """One conversational turn kept in short-term (working) memory."""

    session_id: str
    speaker: str  # raw diarization label
    speaker_role: SpeakerRole = SpeakerRole.OTHER
    text: str
    end_ms: int
    added_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MidTermSummary(BaseModel):
    """A rolling, compressed summary of the conversation so far."""

    session_id: str
    text: str
    covers_until_ms: int  # last transcript end_ms this summary covers
    produced_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class LongTermFact(BaseModel):
    """A retrieved fact from the long-term knowledge base (CRM, RAG, etc.)."""

    id: str
    title: str
    body: str
    score: float = 1.0  # retrieval relevance


class MemorySnapshot(BaseModel):
    """What the copilot agent actually sees on a turn. Cheap to serialize."""

    session_id: str
    short_term: list[ShortTermTurn]
    mid_term: list[MidTermSummary]
    long_term: list[LongTermFact]


def short_term_from_segment(seg: TranscriptSegment) -> ShortTermTurn:
    return ShortTermTurn(
        session_id=seg.session_id,
        speaker=seg.speaker,
        speaker_role=seg.speaker_role,
        text=seg.text,
        end_ms=seg.end_ms,
    )
