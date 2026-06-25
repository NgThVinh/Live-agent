"""Discover + load YAML form files at app boot."""

from __future__ import annotations

from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

from src.forms_runtime.spec import FormYamlSpec


def discover_and_load(forms_dir: Path) -> dict[str, FormYamlSpec]:
    """Walk `forms_dir`, parse every *.yaml, validate, return keyed by `type`.

    Missing dir → returns {}. Validation errors raise `ValueError` with
    a useful message — boot fails loud. The jsonschema library checks
    the embedded `output_schema` is itself well-formed; we don't
    validate form data against it here, just the schema's shape.
    """
    if not forms_dir.is_dir():
        return {}

    catalog: dict[str, FormYamlSpec] = {}
    for path in sorted(forms_dir.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: top-level YAML must be a mapping")
        spec = FormYamlSpec.model_validate(raw)

        # Validate the embedded JSON Schema itself.
        try:
            Draft202012Validator.check_schema(spec.output_schema)
        except Exception as exc:
            raise ValueError(
                f"{path}: output_schema is not a valid JSON Schema: {exc}"
            ) from exc

        if spec.type in catalog:
            raise ValueError(
                f"{path}: duplicate form_type {spec.type!r} "
                f"(already loaded from {catalog[spec.type]!r})"
            )
        catalog[spec.type] = spec

    return catalog
