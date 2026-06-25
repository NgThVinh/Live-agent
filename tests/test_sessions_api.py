"""Full CRUD coverage for /api/v1/sessions."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.app import create_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch) -> TestClient:
    """Yield a TestClient with the lifespan running so `app.state.memory`
    and `app.state.worker_manager` are populated — the DELETE handler
    uses them to clear in-memory state. Plain `TestClient(app)` skips
    the lifespan, which is fine for routes that don't touch lifespan-
    bootstrapped state but breaks `memory_cleared=True` assertions.
    """
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    app = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=tmp_path / "data",
    )
    with TestClient(app) as c:
        yield c


# ──────────────────────────────────────────────────────────────
# Create
# ──────────────────────────────────────────────────────────────

def test_post_session_default_form_type(client: TestClient) -> None:
    r = client.post("/api/v1/sessions", json={})
    assert r.status_code == 201
    body = r.json()
    assert "session_id" in body
    assert body["form_type"] == "form.outpatient_exam"
    assert "created_at" in body
    assert body["name"] is None


def test_post_session_unknown_form_type_returns_400(client: TestClient) -> None:
    r = client.post("/api/v1/sessions", json={"form_type": "form.bogus"})
    assert r.status_code == 400


def test_post_session_writes_config_file(client: TestClient, tmp_path: Path) -> None:
    r = client.post("/api/v1/sessions", json={})
    sid = r.json()["session_id"]
    cfg_path = tmp_path / "sessions" / f"{sid}.json"
    assert cfg_path.exists()


def test_post_session_with_name(client: TestClient) -> None:
    r = client.post("/api/v1/sessions", json={"name": "Acme intake · 2026-06-25"})
    assert r.status_code == 201
    body = r.json()
    assert body["name"] == "Acme intake · 2026-06-25"


def test_post_session_trims_whitespace_name(client: TestClient) -> None:
    r = client.post("/api/v1/sessions", json={"name": "   "})
    assert r.status_code == 201
    assert r.json()["name"] is None


def test_post_session_rejects_oversized_name(client: TestClient) -> None:
    r = client.post("/api/v1/sessions", json={"name": "x" * 201})
    assert r.status_code == 422


# ──────────────────────────────────────────────────────────────
# List
# ──────────────────────────────────────────────────────────────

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


def test_get_sessions_includes_name(client: TestClient) -> None:
    sid = client.post("/api/v1/sessions", json={"name": "Labelled"}).json()["session_id"]
    summaries = client.get("/api/v1/sessions").json()["sessions"]
    one = next(s for s in summaries if s["session_id"] == sid)
    assert one["name"] == "Labelled"


# ──────────────────────────────────────────────────────────────
# Read one
# ──────────────────────────────────────────────────────────────

def test_get_session_returns_config(client: TestClient) -> None:
    sid = client.post(
        "/api/v1/sessions", json={"name": "Read-back test"},
    ).json()["session_id"]
    r = client.get(f"/api/v1/sessions/{sid}")
    assert r.status_code == 200
    body = r.json()
    assert body["session_id"] == sid
    assert body["form_type"] == "form.outpatient_exam"
    assert body["name"] == "Read-back test"
    assert "created_at" in body


def test_get_session_unknown_returns_404(client: TestClient) -> None:
    r = client.get("/api/v1/sessions/s-doesnotexist")
    assert r.status_code == 404


# ──────────────────────────────────────────────────────────────
# Update (PATCH)
# ──────────────────────────────────────────────────────────────

def test_patch_session_updates_name(client: TestClient) -> None:
    sid = client.post("/api/v1/sessions", json={"name": "old"}).json()["session_id"]
    r = client.patch(f"/api/v1/sessions/{sid}", json={"name": "new"})
    assert r.status_code == 200
    assert r.json()["name"] == "new"
    # Persisted to disk — read-back should agree.
    persisted = client.get(f"/api/v1/sessions/{sid}").json()["name"]
    assert persisted == "new"


def test_patch_session_clears_name_with_null(client: TestClient) -> None:
    sid = client.post("/api/v1/sessions", json={"name": "tagged"}).json()["session_id"]
    r = client.patch(f"/api/v1/sessions/{sid}", json={"name": None})
    assert r.status_code == 200
    assert r.json()["name"] is None


def test_patch_session_clears_name_with_whitespace(client: TestClient) -> None:
    sid = client.post("/api/v1/sessions", json={"name": "tagged"}).json()["session_id"]
    r = client.patch(f"/api/v1/sessions/{sid}", json={"name": "   "})
    assert r.status_code == 200
    assert r.json()["name"] is None


def test_patch_session_unknown_returns_404(client: TestClient) -> None:
    r = client.patch("/api/v1/sessions/s-missing", json={"name": "x"})
    assert r.status_code == 404


def test_patch_session_rejects_unknown_field(client: TestClient) -> None:
    sid = client.post("/api/v1/sessions", json={}).json()["session_id"]
    r = client.patch(f"/api/v1/sessions/{sid}", json={"form_type": "form.bogus"})
    # extra="forbid" on SessionUpdateRequest → 422 from FastAPI.
    assert r.status_code == 422


def test_patch_session_rejects_oversized_name(client: TestClient) -> None:
    sid = client.post("/api/v1/sessions", json={}).json()["session_id"]
    r = client.patch(f"/api/v1/sessions/{sid}", json={"name": "x" * 201})
    assert r.status_code == 422


def test_patch_session_does_not_touch_other_fields(client: TestClient) -> None:
    sid = client.post(
        "/api/v1/sessions", json={"name": "first"},
    ).json()["session_id"]
    created_at_before = client.get(f"/api/v1/sessions/{sid}").json()["created_at"]
    client.patch(f"/api/v1/sessions/{sid}", json={"name": "second"})
    after = client.get(f"/api/v1/sessions/{sid}").json()
    # form_type and created_at are immutable.
    assert after["form_type"] == "form.outpatient_exam"
    assert after["created_at"] == created_at_before


# ──────────────────────────────────────────────────────────────
# Delete
# ──────────────────────────────────────────────────────────────

def test_delete_session_removes_config(client: TestClient, tmp_path: Path) -> None:
    sid = client.post("/api/v1/sessions", json={}).json()["session_id"]
    r = client.delete(f"/api/v1/sessions/{sid}")
    assert r.status_code == 200
    body = r.json()
    assert body["session_id"] == sid
    assert body["deleted_files"] == 0
    assert body["memory_cleared"] is True
    # Config file is gone.
    assert not (tmp_path / "sessions" / f"{sid}.json").exists()
    # And the session is no longer listed.
    assert sid not in {s["session_id"] for s in client.get("/api/v1/sessions").json()["sessions"]}


def test_delete_session_clears_audit_log_across_date_buckets(
    client: TestClient, tmp_path: Path,
) -> None:
    sid = client.post("/api/v1/sessions", json={}).json()["session_id"]
    # Synthesize JSONL files for two date buckets.
    persistent = tmp_path / "data"
    for date in ("2026-06-24", "2026-06-25"):
        d = persistent / date
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{sid}.jsonl").write_text(
            '{"kind":"transcript","ts":"2026-06-25T10:00:00Z","session_id":"' + sid + '"}\n',
            encoding="utf-8",
        )
    r = client.delete(f"/api/v1/sessions/{sid}")
    assert r.status_code == 200
    assert r.json()["deleted_files"] == 2
    for date in ("2026-06-24", "2026-06-25"):
        assert not (persistent / date / f"{sid}.jsonl").exists()


def test_delete_session_unknown_returns_404(client: TestClient) -> None:
    r = client.delete("/api/v1/sessions/s-nope")
    assert r.status_code == 404


def test_delete_then_get_returns_404(client: TestClient) -> None:
    sid = client.post("/api/v1/sessions", json={}).json()["session_id"]
    client.delete(f"/api/v1/sessions/{sid}")
    assert client.get(f"/api/v1/sessions/{sid}").status_code == 404


def test_delete_then_patch_returns_404(client: TestClient) -> None:
    sid = client.post("/api/v1/sessions", json={}).json()["session_id"]
    client.delete(f"/api/v1/sessions/{sid}")
    assert client.patch(f"/api/v1/sessions/{sid}", json={"name": "x"}).status_code == 404
