"""FORMS_DIR env var is wired into app boot (precedence: kwarg > env > default)."""

from __future__ import annotations

import importlib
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


def _write_outpatient_yaml(forms_dir: Path) -> None:
    forms_dir.mkdir(parents=True, exist_ok=True)
    (forms_dir / "outpatient_exam.yaml").write_text(_OUTPATIENT_YAML, encoding="utf-8")


@pytest.fixture
def reload_app_module():
    """The FORMS_DIR read happens in `lifespan`, so the env-var effect
    only manifests after the app boots inside a TestClient context
    manager. We don't actually need to reload `app.py` for that — the
    env is read fresh on every lifespan entry. This fixture exists as
    a hook in case future refactors move the read to module import time.
    """
    yield importlib


def test_forms_dir_env_var_overrides_default(
    tmp_path: Path, monkeypatch, reload_app_module
) -> None:
    env_forms_dir = tmp_path / "from_env"
    _write_outpatient_yaml(env_forms_dir)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("FORMS_DIR", str(env_forms_dir))

    from src.app import create_app
    from src.forms_runtime import registry

    app = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=tmp_path / "data",
    )
    with TestClient(app) as c:
        # If FORMS_DIR was honored, the outpatient form is loaded.
        assert "form.outpatient_exam" in registry.get_catalog()
        assert Path(c.app.state.forms_dir) == env_forms_dir
        # And POSTing a session works.
        r = c.post("/api/v1/sessions", json={"form_type": "form.outpatient_exam"})
        assert r.status_code == 201


def test_forms_dir_kwarg_overrides_env(
    tmp_path: Path, monkeypatch, reload_app_module
) -> None:
    """`create_app(forms_dir=...)` must take precedence over `FORMS_DIR` env."""
    env_forms_dir = tmp_path / "from_env"
    kwarg_forms_dir = tmp_path / "from_kwarg"
    _write_outpatient_yaml(env_forms_dir)
    _write_outpatient_yaml(kwarg_forms_dir)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("FORMS_DIR", str(env_forms_dir))

    from src.app import create_app

    app = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=tmp_path / "data",
        forms_dir=kwarg_forms_dir,
    )
    with TestClient(app) as c:
        assert Path(c.app.state.forms_dir) == kwarg_forms_dir
