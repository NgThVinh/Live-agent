"""Wire models for the sessions API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SessionMintRequest(BaseModel):
    form_type: str = Field(default="form.outpatient_exam")
    name: str | None = Field(default=None, max_length=200)
    form_sha: str = Field(default="", max_length=64)


class SessionMintResponse(BaseModel):
    session_id: str
    created_at: datetime
    form_type: str
    name: str | None = None
    form_sha: str = ""


class SessionSummary(BaseModel):
    session_id: str
    created_at: datetime
    last_event_at: datetime | None = None
    form_type: str
    status: str  # "live" | "closed"
    event_count: int
    name: str | None = None
    form_sha: str = ""


class SessionUpdateRequest(BaseModel):
    """PATCH body for `PATCH /sessions/{sid}`.

    Only `name` is mutable today — every other field is part of the
    immutable mint-time metadata (form_type, created_at). The model
    is intentionally a partial: omit `name` to leave it untouched,
    send `null` (or whitespace) to clear it.
    """

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, max_length=200)


class SessionDeleteResponse(BaseModel):
    """Returned by `DELETE /sessions/{sid}` so clients can confirm what
    was torn down (the audit log isn't part of the response — we
    just return counts to make idempotent deletes cheap to detect)."""

    session_id: str
    deleted_files: int  # JSONL audit-log files removed across all date buckets
    memory_cleared: bool