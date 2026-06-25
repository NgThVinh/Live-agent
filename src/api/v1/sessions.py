"""Session management endpoints.

POST   /api/v1/sessions              mint a new session
GET    /api/v1/sessions              list all sessions known to the system
GET    /api/v1/sessions/{sid}        read one session
PATCH  /api/v1/sessions/{sid}        update mutable fields (only `name` today)
DELETE /api/v1/sessions/{sid}        remove a session + its audit log + memory
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from src.forms_runtime.registry import resolve_form_spec
from src.memory import MemoryStore
from src.persistence.session_config import (
    SessionConfig,
    delete_session_config,
    load_session_config,
    normalize_session_name,
    save_session_config,
)
from src.schemas.session import (
    SessionDeleteResponse,
    SessionMintRequest,
    SessionMintResponse,
    SessionSummary,
    SessionUpdateRequest,
)

router = APIRouter(tags=["sessions"])


@router.post("/sessions", status_code=201, response_model=SessionMintResponse)
def mint_session(req: SessionMintRequest, request: Request) -> SessionMintResponse:
    try:
        spec = resolve_form_spec(req.form_type)
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail={
                "error": str(e),
                "valid_form_types": sorted(request.app.state.forms_catalog),
            },
        ) from e
    sessions_dir: Path = request.app.state.sessions_dir
    sid = f"s-{uuid.uuid4().hex[:8]}"
    cfg = SessionConfig(
        session_id=sid,
        created_at=datetime.now(UTC),
        form_type=spec.type,
        name=normalize_session_name(req.name),
        form_sha=req.form_sha,
    )
    save_session_config(sessions_dir, cfg)
    return SessionMintResponse(
        session_id=cfg.session_id,
        created_at=cfg.created_at,
        form_type=cfg.form_type,
        name=cfg.name,
        form_sha=cfg.form_sha,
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
                name=cfg.name,
                form_sha=cfg.form_sha,
            ))
    return {"sessions": [s.model_dump(mode="json") for s in sessions]}


@router.get("/sessions/{session_id}", response_model=SessionMintResponse)
def get_session(session_id: str, request: Request) -> SessionMintResponse:
    """Read a single session's metadata. The audit-log stats
    (`event_count`, `last_event_at`, `status`) are intentionally NOT
    part of this response — they live on `GET /sessions`."""
    sessions_dir: Path = request.app.state.sessions_dir
    cfg = load_session_config(sessions_dir, session_id)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"unknown session: {session_id}")
    return SessionMintResponse(
        session_id=cfg.session_id,
        created_at=cfg.created_at,
        form_type=cfg.form_type,
        name=cfg.name,
        form_sha=cfg.form_sha,
    )


@router.patch("/sessions/{session_id}", response_model=SessionMintResponse)
def patch_session(
    session_id: str,
    req: SessionUpdateRequest,
    request: Request,
) -> SessionMintResponse:
    """Update the mutable fields of a session. Today the only
    mutable field is `name` — passing `null` or whitespace clears it."""
    sessions_dir: Path = request.app.state.sessions_dir
    cfg = load_session_config(sessions_dir, session_id)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"unknown session: {session_id}")
    cfg.name = normalize_session_name(req.name)
    save_session_config(sessions_dir, cfg)
    return SessionMintResponse(
        session_id=cfg.session_id,
        created_at=cfg.created_at,
        form_type=cfg.form_type,
        name=cfg.name,
        form_sha=cfg.form_sha,
    )


@router.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
async def delete_session(session_id: str, request: Request) -> SessionDeleteResponse:
    """Tear down a session:
      * remove the config file (`data/sessions/{sid}.json`)
      * remove the JSONL audit log across every date bucket
      * clear in-memory memory (short / mid / long term)

    After this returns, `GET /sessions` no longer lists the session,
    `GET /sessions/{sid}` returns 404, and a fresh `POST /sessions`
    with the same id is impossible because ids are random hex.

    The LiveKit bridge refcount is left alone — it'll auto-release
    when the dashboard's WS closes. The persistent store's session
    close marker is implied by the missing file."""
    sessions_dir: Path = request.app.state.sessions_dir
    persistent_dir: Path = request.app.state.persistent_dir

    # Validate up front so DELETE on an unknown id returns 404 instead
    # of silently reporting "deleted 0 files, cleared 0 memory".
    cfg = load_session_config(sessions_dir, session_id)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"unknown session: {session_id}")

    # Memory first — keeps the in-memory state consistent even if the
    # JSONL scrub below raises (e.g. permission error on a file).
    memory: MemoryStore | None = getattr(request.app.state, "memory", None)
    if memory is None:
        # Worker manager wraps a MemoryStore — prefer that if we have
        # it (the route handler at /sessions/{sid}/memory uses this).
        wm = getattr(request.app.state, "worker_manager", None)
        memory = getattr(wm, "memory", None) if wm is not None else None
    memory_cleared = False
    if memory is not None:
        await memory.clear_session(session_id)
        memory_cleared = True

    # Remove JSONL files for this session across all date buckets.
    deleted_files = 0
    if persistent_dir.is_dir():
        for date_dir in persistent_dir.iterdir():
            if not date_dir.is_dir():
                continue
            f = date_dir / f"{session_id}.jsonl"
            if f.exists():
                f.unlink()
                deleted_files += 1

    # Remove the config last so a partial failure leaves the session
    # discoverable in `GET /sessions` and the user can retry.
    delete_session_config(sessions_dir, session_id)

    return SessionDeleteResponse(
        session_id=session_id,
        deleted_files=deleted_files,
        memory_cleared=memory_cleared,
    )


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