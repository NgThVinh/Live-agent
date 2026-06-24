"""Tiny session metadata store.

Each session has a single JSON file at `<dir>/<sid>.json` containing
the immutable metadata (form_type, created_at). The audit log lives
separately under `<persistent_dir>/<YYYY-MM-DD>/<sid>.jsonl`.

This file is read once when the SSE handler constructs its AppState
template (and by `FormExtractionWorker` to pick the right agent) and
written once on session mint.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field


class SessionConfig(BaseModel):
    """Immutable metadata for one session."""

    session_id: str
    form_type: str = "form.outpatient_exam"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def save_session_config(dir: Path, config: SessionConfig) -> Path:
    """Write a session config atomically. Returns the file path."""
    dir.mkdir(parents=True, exist_ok=True)
    final = dir / f"{config.session_id}.json"
    tmp = final.with_suffix(".json.tmp")
    tmp.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp, final)
    return final


def load_session_config(dir: Path, session_id: str) -> SessionConfig | None:
    """Load a session config by id. Returns None if no such session."""
    p = dir / f"{session_id}.json"
    if not p.exists():
        return None
    return SessionConfig.model_validate_json(p.read_text(encoding="utf-8"))