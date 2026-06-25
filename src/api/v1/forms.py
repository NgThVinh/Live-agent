"""Catalog API: list + detail.

The catalog is read-only at runtime — the forms/ directory is loaded
once at boot, and there is no endpoint to add or remove a form type
without a process restart. (YAGNI: a POST /forms endpoint is out of
scope; adding a form is a YAML file + restart.)
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.forms_runtime.registry import get_catalog, resolve_form_spec
from src.schemas.forms import FormDetail, FormFieldSummary, FormListResponse, FormSummary

router = APIRouter(tags=["forms"])


@router.get("/forms", response_model=FormListResponse)
def list_forms() -> FormListResponse:
    specs = list(get_catalog().values())
    return FormListResponse(
        forms=[
            FormSummary(
                type=s.type,
                title=s.title,
                description=s.description,
                field_count=len(s.fields),
            )
            for s in sorted(specs, key=lambda s: s.type)
        ],
    )


@router.get("/forms/{form_type}", response_model=FormDetail)
def get_form(form_type: str) -> FormDetail:
    try:
        spec = resolve_form_spec(form_type)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return FormDetail(
        type=spec.type,
        title=spec.title,
        description=spec.description,
        fields=[
            FormFieldSummary(
                name=f.name,
                type=f.type,
                required=f.required,
                enum=f.enum,
                description=f.description,
            )
            for f in spec.fields
        ],
        output_schema=spec.output_schema,
    )
