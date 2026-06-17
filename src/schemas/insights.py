"""Insight schemas — what the Gemini copilot worker publishes to `insights.*`."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from src.schemas.transcript import SpeakerRole

Speaker = str  # raw diarization label; role lives on `speaker_role`


class InsightType(str, Enum):
    """The kind of UI card the dashboard should render."""

    SUMMARY = "summary"
    SUGGESTED_QUESTION = "suggested_question"
    SUGGESTED_RESPONSE = "suggested_response"
    SENTIMENT_ALERT = "sentiment_alert"
    ACTION_ITEM = "action_item"
    CODING_HINT = "coding_hint"


class InsightUrgency(str, Enum):
    INFO = "info"
    NORMAL = "normal"
    HIGH = "high"


class InsightSource(BaseModel):
    """Provenance — which transcript turn(s) triggered this insight."""

    session_id: str
    speaker: Speaker = Field(..., description="Raw diarization label (e.g. SPEAKER_00)")
    speaker_role: SpeakerRole = SpeakerRole.OTHER
    start_ms: int
    end_ms: int


class CopilotInsight(BaseModel):
    """A single piece of advice for the human agent."""

    session_id: str
    type: InsightType
    urgency: InsightUrgency = InsightUrgency.NORMAL
    title: str = Field(..., max_length=120, description="Short UI headline")
    body: str = Field(..., description="Longer explanation, ≤ ~3 sentences")
    rationale: str | None = Field(None, description="Why the model is suggesting this")
    source: InsightSource
    produced_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
