"""POST /sessions + GET /sessions."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.app import create_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    app = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=tmp_path / "data",
    )
    return TestClient(app)


def test_post_session_default_form_type(client: TestClient) -> None:
    r = client.post("/api/v1/sessions", json={})
    assert r.status_code == 201
    body = r.json()
    assert "session_id" in body
    assert body["form_type"] == "form.outpatient_exam"
    assert "created_at" in body


def test_post_session_unknown_form_type_returns_400(client: TestClient) -> None:
    r = client.post("/api/v1/sessions", json={"form_type": "form.bogus"})
    assert r.status_code == 400


def test_post_session_writes_config_file(client: TestClient, tmp_path: Path) -> None:
    r = client.post("/api/v1/sessions", json={})
    sid = r.json()["session_id"]
    cfg_path = tmp_path / "sessions" / f"{sid}.json"
    assert cfg_path.exists()


def test_get_sessions_empty(client: TestClient) -> None:
    r = client.get("/api/v1/sessions")
    assert r.status_code == 200
    assert r.json() == {"sessions": []}


def test_get_sessions_lists_created(client: TestClient) -> None:
    a = client.post("/api/v1/sessions", json={}).json()
    b = client.post("/api/v1/sessions", json={}).json()
    r = client.get("/api/v1/sessions")
    sids = {s["session_id"] for s in r.json()["sessions"]}
    assert {a["session_id"], b["session_id"]} <= sids
