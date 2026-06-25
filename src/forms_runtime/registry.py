"""Process-wide form catalog accessor.

The catalog is built once at app boot by `loader.discover_and_load`
and installed via `set_catalog(...)`. The rest of the app reads it
through `get`, `list_specs`, and `resolve_form_spec`. Tests swap the
catalog directly to avoid touching the filesystem.
"""

from __future__ import annotations

from src.forms_runtime.spec import FormYamlSpec

_catalog: dict[str, FormYamlSpec] = {}


def set_catalog(catalog: dict[str, FormYamlSpec]) -> None:
    """Replace the in-process catalog. Called from `app.lifespan` at boot."""
    global _catalog
    _catalog = dict(catalog)


def get_catalog() -> dict[str, FormYamlSpec]:
    return _catalog


def get(form_type: str) -> FormYamlSpec | None:
    return _catalog.get(form_type)


def list_specs() -> list[FormYamlSpec]:
    return sorted(_catalog.values(), key=lambda s: s.type)


def resolve_form_spec(form_type: str) -> FormYamlSpec:
    """Look up a form spec by type. Raises `ValueError` if unknown.

    Same signature as the pre-2026-06-25 `agents.form_registry` — the
    rest of the codebase imports this name from `agents.form_registry`
    (a thin re-export) so the migration is one line.
    """
    spec = _catalog.get(form_type)
    if spec is None:
        valid = sorted(_catalog)
        raise ValueError(
            f"Unknown form_type: {form_type!r}. Supported: {valid}"
        )
    return spec
