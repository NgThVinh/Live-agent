"""Registry of supported clinical form types.

Each form type has a `FormSpec` describing:
  * the canonical `type` string used on the wire
  * the field schema (allowed keys + their Python types)
  * the pydantic-ai agent factory (lazy — only built when needed)
  * the Pydantic output schema the agent must conform to

Today the registry has one entry: `form.outpatient_exam`. Future form
types (consultation, discharge summary) add their own entries here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel

from src.agents.schemas import OutpatientExamExtraction

if TYPE_CHECKING:
    from pydantic_ai import Agent


@dataclass(frozen=True)
class FormSpec:
    """Static description of one clinical form type."""

    type: str
    fields: tuple[str, ...]
    field_types: dict[str, type]
    agent_factory: Callable[[], "Agent[None, BaseModel]"]
    output_schema: type[BaseModel]


def build_outpatient_exam_agent() -> "Agent[None, OutpatientExamExtraction]":
    """Lazy import + agent factory for the outpatient exam form."""
    from src.agents.extractor import _build_extractor_agent
    return _build_extractor_agent()


FORM_REGISTRY: dict[str, FormSpec] = {
    "form.outpatient_exam": FormSpec(
        type="form.outpatient_exam",
        fields=(
            "chief_complaint",
            "medical_history",
            "symptoms",
            "clinical_findings",
            "diagnosis",
            "lab_orders",
            "prescriptions",
        ),
        field_types={
            "chief_complaint": str,
            "medical_history": str,
            "symptoms": list[str],
            "clinical_findings": str,
            "diagnosis": str,
            "lab_orders": list[str],
            "prescriptions": list[str],
        },
        agent_factory=build_outpatient_exam_agent,
        output_schema=OutpatientExamExtraction,
    ),
}


def resolve_form_spec(form_type: str) -> FormSpec:
    """Look up a form spec by type. Raises `ValueError` if unknown."""
    if form_type not in FORM_REGISTRY:
        raise ValueError(
            f"Unknown form_type: {form_type!r}. "
            f"Supported: {sorted(FORM_REGISTRY)}"
        )
    return FORM_REGISTRY[form_type]