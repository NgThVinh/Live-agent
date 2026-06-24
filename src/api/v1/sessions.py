"""Session management endpoints.

POST /api/v1/sessions     mint a new session; writes data/sessions/<sid>.json
GET  /api/v1/sessions     list all sessions known to the system
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from src.agents.form_registry import resolve_form_spec
from src.persistence.session_config import SessionConfig, save_session_config
from src.schemas.session import SessionMintRequest, SessionMintResponse, SessionSummary

router = APIRouter(tags=["sessions"])


@router.post("/sessions", status_code=201, response_model=SessionMintResponse)
def mint_session(req: SessionMintRequest, request: Request) -> SessionMintResponse:
    try:
        spec = resolve_form_spec(req.form_type)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    sessions_dir: Path = request.app.state.sessions_dir
    sid = f"s-{uuid.uuid4().hex[:8]}"
    cfg = SessionConfig(
        session_id=sid,
        created_at=datetime.now(UTC),
        form_type=spec.type,
    )
    save_session_config(sessions_dir, cfg)
    return SessionMintResponse(
        session_id=cfg.session_id,
        created_at=cfg.created_at,
        form_type=cfg.form_type,
    )


@router.get("/sessions", response_model=dict)
def list_sessions(request: Request) -> dict:
    sessions_dir: Path = request.app.state.sessions_dir
    persistent_dir: Path = request.app.state.persistent_dir

    sessions: list[SessionSummary] = []
    if sessions_dir.is_dir():
        for cfg_path in sorted(sessions_dir.glob("*.json")):
            cfg = SessionConfig.model_validate_json(cfg_path.read_text())
            last_event_at, event_count = _scan_persistent(persistent_dir, cfg.session_id)
            sessions.append(SessionSummary(
                session_id=cfg.session_id,
                created_at=cfg.created_at,
                last_event_at=last_event_at,
                form_type=cfg.form_type,
                status="closed" if _has_session_close(persistent_dir, cfg.session_id) else "live",
                event_count=event_count,
            ))
    return {"sessions": [s.model_dump(mode="json") for s in sessions]}


def _scan_persistent(persistent_dir: Path, session_id: str) -> tuple[datetime | None, int]:
    last_ts: datetime | None = None
    count = 0
    if not persistent_dir.is_dir():
        return None, 0
    for date_dir in persistent_dir.iterdir():
        if not date_dir.is_dir():
            continue
        f = date_dir / f"{session_id}.jsonl"
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            ts_str = rec.get("ts")
            if ts_str:
                ts = datetime.fromisoformat(ts_str)
                if last_ts is None or ts > last_ts:
                    last_ts = ts
            count += 1
    return last_ts, count


def _has_session_close(persistent_dir: Path, session_id: str) -> bool:
    if not persistent_dir.is_dir():
        return False
    for date_dir in persistent_dir.iterdir():
        if not date_dir.is_dir():
            continue
        f = date_dir / f"{session_id}.jsonl"
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("kind") == "session_close":
                return True
    return False