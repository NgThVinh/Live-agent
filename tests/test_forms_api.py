"""Catalog API: GET /forms and GET /forms/{type}."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient


_CONSULT_YAML = {
    "type": "form.consult",
    "title": "Consultation",
    "description": "Initial consult form",
    "fields": [
        {"name": "reason", "type": "string", "required": True,
         "description": "Why the patient came in."},
        {"name": "meds", "type": "string_list", "required": False},
    ],
    "output_schema": {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "meds": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["reason"],
    },
    "prompt": "Fill the consult form.",
}


@pytest.fixture
def forms_dir(tmp_path: Path) -> Path:
    """Write the consult form YAML to a tmp dir; return that dir."""
    d = tmp_path / "forms"
    d.mkdir(parents=True, exist_ok=True)
    (d / "consult.yaml").write_text(
        yaml.safe_dump(_CONSULT_YAML, sort_keys=False), encoding="utf-8"
    )
    return d


@pytest.fixture
def client(tmp_path: Path, monkeypatch, forms_dir: Path) -> TestClient:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    from src.app import create_app

    app = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=tmp_path / "data",
        forms_dir=forms_dir,
    )
    with TestClient(app) as c:
        yield c


def test_list_forms(client: TestClient) -> None:
    r = client.get("/api/v1/forms")
    assert r.status_code == 200
    body = r.json()
    assert "forms" in body
    assert len(body["forms"]) == 1
    summary = body["forms"][0]
    assert summary["type"] == "form.consult"
    assert summary["title"] == "Consultation"
    assert summary["field_count"] == 2


def test_get_form_detail(client: TestClient) -> None:
    r = client.get("/api/v1/forms/form.consult")
    assert r.status_code == 200
    body = r.json()
    assert body["type"] == "form.consult"
    assert len(body["fields"]) == 2
    assert body["fields"][0]["name"] == "reason"
    assert body["fields"][0]["type"] == "string"
    assert body["fields"][0]["required"] is True
    # Prompt is server-side only.
    assert "prompt" not in body
    # output_schema is exposed for client-side validation.
    assert body["output_schema"]["type"] == "object"


def test_get_form_unknown_returns_404(client: TestClient) -> None:
    r = client.get("/api/v1/forms/form.bogus")
    assert r.status_code == 404


def test_list_forms_empty_catalog(tmp_path: Path, monkeypatch) -> None:
    """No YAML files in forms_dir → empty catalog."""
    empty_forms_dir = tmp_path / "empty_forms"
    empty_forms_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    from src.app import create_app

    app = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=tmp_path / "data",
        forms_dir=empty_forms_dir,
    )
    with TestClient(app) as c:
        r = c.get("/api/v1/forms")
        assert r.status_code == 200
        assert r.json() == {"forms": []}
