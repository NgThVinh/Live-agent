"""Registry: lookup by form_type, raises on unknown."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.forms_runtime.spec import FormYamlSpec


def _spec(form_type: str = "form.demo") -> FormYamlSpec:
    return FormYamlSpec(
        type=form_type, title="Demo", description="",
        fields=(), output_schema={"type": "object"}, prompt="",
    )


def test_set_and_get(tmp_path: Path) -> None:
    from src.forms_runtime import registry

    registry.set_catalog({"form.demo": _spec()})
    try:
        assert registry.resolve_form_spec("form.demo").title == "Demo"
    finally:
        registry.set_catalog({})


def test_resolve_unknown_raises() -> None:
    from src.forms_runtime import registry

    registry.set_catalog({})
    with pytest.raises(ValueError, match="form.nope"):
        registry.resolve_form_spec("form.nope")


def test_get_returns_none_for_unknown() -> None:
    from src.forms_runtime import registry

    registry.set_catalog({})
    assert registry.get("form.nope") is None


def test_catalog_len_and_contains() -> None:
    from src.forms_runtime import registry

    registry.set_catalog({"form.a": _spec("form.a"), "form.b": _spec("form.b")})
    try:
        assert len(registry.get_catalog()) == 2
        assert "form.a" in registry.get_catalog()
    finally:
        registry.set_catalog({})


def test_list_returns_all_specs_sorted() -> None:
    from src.forms_runtime import registry

    registry.set_catalog({"form.b": _spec("form.b"), "form.a": _spec("form.a")})
    try:
        types = [s.type for s in registry.list_specs()]
        assert types == ["form.a", "form.b"]
    finally:
        registry.set_catalog({})
