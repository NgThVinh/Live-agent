"""Tiny session metadata store.

Each session has a single JSON file at `<dir>/<sid>.json` containing
the mutable metadata (form_type, created_at, name). The audit log
lives separately under `<persistent_dir>/<YYYY-MM-DD>/<sid>.jsonl`.

This file is read once when the SSE handler constructs its AppState
template (and by `FormExtractionWorker` to pick the right agent) and
written on session mint and on PATCH /sessions/{sid} (name update).
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field


class SessionConfig(BaseModel):
    """Metadata for one session. `name` is mutable via PATCH."""

    session_id: str
    form_type: str = "form.outpatient_exam"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    name: str | None = Field(default=None, max_length=200)
    # SHA-256 of the YAML bytes at mint time. Detects "the YAML changed
    # since this session started" without versioning. Optional for
    # back-compat with sessions minted before this field existed.
    form_sha: str = ""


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


def delete_session_config(dir: Path, session_id: str) -> bool:
    """Delete the config file for a session. Returns True if removed.

    Idempotent: returns False when no such config exists.
    """
    p = dir / f"{session_id}.json"
    if not p.exists():
        return False
    p.unlink()
    return True


def normalize_session_name(value: str | None) -> str | None:
    """Trim whitespace and treat empty/whitespace-only as `None`.

    The same rule applies to both mint and update paths so that
    `PATCH /sessions/{sid} {"name": "   "}` reliably clears the label
    instead of storing a blank string.
    """
    if value is None:
        return None
    trimmed = value.strip()
    return trimmed if trimmed else None