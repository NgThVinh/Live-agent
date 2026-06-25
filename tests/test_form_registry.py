"""FormRegistry lookup + schema validation."""

from __future__ import annotations

import pytest

from src.agents.form_registry import (
    FORM_REGISTRY,
    FormSpec,
    resolve_legacy_form_spec,
)
from src.agents.schemas import OutpatientExamExtraction


def test_registry_has_outpatient_exam() -> None:
    assert "form.outpatient_exam" in FORM_REGISTRY


def test_resolve_outpatient_exam() -> None:
    spec = resolve_legacy_form_spec("form.outpatient_exam")
    assert isinstance(spec, FormSpec)
    assert spec.type == "form.outpatient_exam"
    assert spec.output_schema is OutpatientExamExtraction
    assert "chief_complaint" in spec.fields
    assert "symptoms" in spec.fields


def test_resolve_unknown_form_type_raises() -> None:
    with pytest.raises(ValueError, match="Unknown form_type"):
        resolve_legacy_form_spec("form.unknown")


def test_form_spec_fields_are_tuple() -> None:
    spec = resolve_legacy_form_spec("form.outpatient_exam")
    assert isinstance(spec.fields, tuple)


def test_form_spec_field_types_include_list_for_symptoms() -> None:
    spec = resolve_legacy_form_spec("form.outpatient_exam")
    assert spec.field_types["symptoms"] == list[str]


def test_outpatient_exam_extraction_is_alias() -> None:
    """The old ExtractionAgentOutput is now an alias for OutpatientExamExtraction."""
    from src.agents.schemas import ExtractionAgentOutput
    assert ExtractionAgentOutput is OutpatientExamExtraction