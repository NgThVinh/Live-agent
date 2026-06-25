"""POST /api/v1/sessions validates form_type against the YAML catalog."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient


_OUTPATIENT_YAML = (
    "type: form.outpatient_exam\n"
    "title: Outpatient Examination\n"
    "description: Single-visit outpatient exam form.\n"
    "fields: []\n"
    "output_schema: {type: object}\n"
    "prompt: hi\n"
)


@pytest.fixture
def client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    forms_dir = tmp_path / "forms"
    forms_dir.mkdir()
    (forms_dir / "outpatient_exam.yaml").write_text(_OUTPATIENT_YAML, encoding="utf-8")
    from src.app import create_app

    app = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=tmp_path / "data",
        forms_dir=forms_dir,
    )
    with TestClient(app) as c:
        yield c


def test_mint_with_known_form_type_works(client: TestClient) -> None:
    r = client.post("/api/v1/sessions", json={"form_type": "form.outpatient_exam"})
    assert r.status_code == 201
    assert r.json()["form_type"] == "form.outpatient_exam"


def test_mint_with_unknown_form_type_returns_400(client: TestClient) -> None:
    r = client.post("/api/v1/sessions", json={"form_type": "form.bogus"})
    assert r.status_code == 400
    body = r.json()
    assert "form.bogus" in body["detail"]["error"]
    assert "form.outpatient_exam" in body["detail"]["valid_form_types"]


def test_mint_stamps_form_sha(client: TestClient) -> None:
    r = client.post(
        "/api/v1/sessions",
        json={"form_type": "form.outpatient_exam", "form_sha": "abc123"},
    )
    assert r.status_code == 201
    assert r.json()["form_sha"] == "abc123"
    # And it persists — read back.
    sid = r.json()["session_id"]
    g = client.get(f"/api/v1/sessions/{sid}")
    assert g.json()["form_sha"] == "abc123"
