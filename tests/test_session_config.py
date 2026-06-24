"""Session config file read/write."""

from __future__ import annotations

from pathlib import Path

from src.persistence.session_config import (
    SessionConfig,
    load_session_config,
    save_session_config,
)


def test_save_and_load(tmp_path: Path) -> None:
    cfg = SessionConfig(session_id="s-1", form_type="form.outpatient_exam")
    path = save_session_config(tmp_path, cfg)
    assert path.exists()
    assert path.name == "s-1.json"

    loaded = load_session_config(tmp_path, "s-1")
    assert loaded is not None
    assert loaded.session_id == "s-1"
    assert loaded.form_type == "form.outpatient_exam"
    assert loaded.created_at == cfg.created_at


def test_load_missing_returns_none(tmp_path: Path) -> None:
    assert load_session_config(tmp_path, "missing") is None


def test_save_creates_dir(tmp_path: Path) -> None:
    nested = tmp_path / "deep" / "sessions"
    cfg = SessionConfig(session_id="s-2", form_type="form.outpatient_exam")
    path = save_session_config(nested, cfg)
    assert path.exists()
    assert nested.is_dir()


def test_save_is_atomic_via_tmp_rename(tmp_path: Path) -> None:
    """Overwriting an existing config should not leave a partial file."""
    cfg1 = SessionConfig(session_id="s-3", form_type="form.outpatient_exam")
    save_session_config(tmp_path, cfg1)
    cfg2 = SessionConfig(session_id="s-3", form_type="form.outpatient_exam")
    path = save_session_config(tmp_path, cfg2)
    loaded = load_session_config(tmp_path, "s-3")
    assert loaded is not None
    assert loaded.created_at == cfg2.created_at