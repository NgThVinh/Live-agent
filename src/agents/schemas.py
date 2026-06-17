"""Schemas exchanged with the LLM.

These are kept separate from `src/schemas/insights.py` because the LLM
returns a slightly different shape (it doesn't have timestamps, it doesn't
fill in `produced_at`, etc). We adapt one to the other in `copilot.py`.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.schemas.insights import InsightType, InsightUrgency


class CopilotAgentOutput(BaseModel):
    """Structured output from the Gemini copilot agent."""

    type: InsightType
    urgency: InsightUrgency = InsightUrgency.NORMAL
    title: str = Field(..., max_length=120)
    body: str = Field(..., description="1-3 sentence explanation")
    rationale: str | None = Field(
        None, description="Why the model is suggesting this, grounded in the transcript"
    )


class SummaryAgentOutput(BaseModel):
    """Output from the mid-term memory summarizer agent."""

    summary: str = Field(..., description="≤ 6 sentences compressing the rolling window")
    key_facts: list[str] = Field(
        default_factory=list, description="Atomic facts to retain verbatim (e.g. 'A1c 7.8 six months ago')"
    )
