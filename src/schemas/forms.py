"""Wire models for the form catalog API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class FormFieldSummary(BaseModel):
    name: str
    type: str
    required: bool
    enum: list[str] | None = None
    description: str = ""


class FormSummary(BaseModel):
    type: str
    title: str
    description: str
    field_count: int


class FormDetail(BaseModel):
    type: str
    title: str
    description: str
    fields: list[FormFieldSummary]
    output_schema: dict[str, Any] = Field(default_factory=dict)
    # NOTE: prompt is server-side only — never expose to the client.


class FormListResponse(BaseModel):
    forms: list[FormSummary]
