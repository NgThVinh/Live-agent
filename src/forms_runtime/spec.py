"""Pydantic models for the YAML form schema."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

FormFieldType = Literal["string", "integer", "number", "boolean", "string_list"]

#: JSON Schema describing the shape a form's filled output must conform to.
#: Stored verbatim in the YAML's `output_schema` field and validated by the
#: jsonschema library; declared here so consumers can type-hint against it
#: instead of repeating `dict[str, Any]` everywhere.
FormOutputSchema = dict[str, Any]


class FormFieldSpec(BaseModel):
    """One field in a form's schema."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=100)
    type: FormFieldType
    required: bool = False
    description: str = ""
    enum: list[str] | None = None

    @field_validator("enum")
    @classmethod
    def _enum_only_for_strings(cls, v: list[str] | None, info: Any) -> list[str] | None:
        if v is not None and info.data.get("type") not in ("string",):
            raise ValueError("enum is only allowed for type=string fields")
        return v


class FormYamlSpec(BaseModel):
    """Top-level form definition (one YAML file)."""

    model_config = ConfigDict(extra="forbid")

    type: str = Field(..., pattern=r"^form\.[a-z][a-z0-9_]*$")
    title: str = Field(..., min_length=1)
    description: str = ""
    fields: tuple[FormFieldSpec, ...] = Field(default_factory=tuple)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    prompt: str = ""

    @field_validator("fields")
    @classmethod
    def _unique_field_names(cls, v: tuple[FormFieldSpec, ...]) -> tuple[FormFieldSpec, ...]:
        names = [f.name for f in v]
        if len(names) != len(set(names)):
            raise ValueError("field names must be unique within a form")
        return v
