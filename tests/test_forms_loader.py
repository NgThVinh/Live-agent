"""Loader: discover + parse + validate YAML form files."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_discover_loads_outpatient_exam_yaml(tmp_path: Path) -> None:
    # Copy the project-shipped outpatient_exam.yaml into a temp dir.
    src = Path(__file__).resolve().parents[1] / "forms" / "outpatient_exam.yaml"
    dst = tmp_path / "outpatient_exam.yaml"
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    from src.forms_runtime.loader import discover_and_load

    catalog = discover_and_load(tmp_path)
    assert "form.outpatient_exam" in catalog
    spec = catalog["form.outpatient_exam"]
    assert spec.title == "Outpatient Examination"
    assert len(spec.fields) == 7
    assert spec.fields[0].name == "chief_complaint"
    assert spec.fields[0].required is True
    assert spec.fields[0].type == "string"


def test_discover_raises_on_unknown_field_type(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "type: form.bad\n"
        "title: Bad\n"
        "description: x\n"
        "fields:\n"
        "  - {name: x, type: not_a_real_type, required: false}\n"
        "output_schema: {type: object}\n"
        "prompt: hi\n",
        encoding="utf-8",
    )
    from src.forms_runtime.loader import discover_and_load

    with pytest.raises(ValueError, match=r"fields\.0\.type"):
        discover_and_load(tmp_path)


def test_discover_raises_on_invalid_output_schema(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "type: form.bad\n"
        "title: t\ndescription: d\n"
        "fields: []\n"
        "output_schema: {type: object, properties: not_a_dict}\n"
        "prompt: p\n",
        encoding="utf-8",
    )
    from src.forms_runtime.loader import discover_and_load

    with pytest.raises(ValueError, match="output_schema"):
        discover_and_load(tmp_path)


def test_discover_raises_when_stem_does_not_match_type(tmp_path: Path) -> None:
    # File stem is "good_form" but the type field claims form.different_thing.
    # The loader must catch this coupling mismatch.
    bad = tmp_path / "good_form.yaml"
    bad.write_text(
        "type: form.different_thing\n"
        "title: t\ndescription: d\n"
        "fields: []\n"
        "output_schema: {type: object}\n"
        "prompt: p\n",
        encoding="utf-8",
    )
    from src.forms_runtime.loader import discover_and_load

    with pytest.raises(ValueError, match="form.good_form"):
        discover_and_load(tmp_path)


def test_discover_returns_empty_dict_when_dir_missing(tmp_path: Path) -> None:
    from src.forms_runtime.loader import discover_and_load

    catalog = discover_and_load(tmp_path / "does-not-exist")
    assert catalog == {}
