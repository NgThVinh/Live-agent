"""Pydantic schemas for agent inputs/outputs.

NOTE: `OutpatientExamExtraction` is the legacy compile-time schema for
the hard-coded `form.outpatient_exam`. New code uses a JSON Schema
declared in `forms/outpatient_exam.yaml` and the agent's output_type
is `dict`. The class is kept here so existing test fixtures keep
working; new code should not import it.

These are kept separate from `src/schemas/insights.py` because the LLM
returns a slightly different shape (it doesn't have timestamps, it doesn't
fill in `produced_at`, etc). We adapt one to the other in `copilot.py`.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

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


class OutpatientExamExtraction(BaseModel):
    """Structured extraction for the Outpatient Examination Form.

    This is the agent's output for the `form.outpatient_exam` form type.
    Each field corresponds to a column on the form. The model is
    instructed to emit only the keys it can confidently fill from the
    snippet; an empty payload means "no clinical signal here".

    Values are intentionally permissive (str OR list[str]) because the
    model may return either depending on the snippet shape:
      * `"duration": "3 days"`           — scalar
      * `"symptoms": ["chest pain"]`     — list
      * `"diagnosis": "angina"`          — scalar
    """

    model_config = ConfigDict(extra="forbid")

    chief_complaint: str | list[str] | None = None
    medical_history: str | list[str] | None = None
    symptoms: str | list[str] | None = None
    clinical_findings: str | list[str] | None = None
    diagnosis: str | list[str] | None = None
    lab_orders: str | list[str] | None = None
    prescriptions: str | list[str] | None = None

    def non_empty(self) -> dict[str, Any]:
        """Return only the keys that are actually populated."""
        return {
            k: v
            for k, v in self.model_dump().items()
            if v not in (None, "", [])
        }


# Backwards-compat alias. New code should reference OutpatientExamExtraction
# directly. Existing callers (form_extraction_worker.py today) keep working.
ExtractionAgentOutput = OutpatientExamExtraction
