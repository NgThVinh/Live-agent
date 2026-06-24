"""Wire models for the sessions API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class SessionMintRequest(BaseModel):
    form_type: str = Field(default="form.outpatient_exam")


class SessionMintResponse(BaseModel):
    session_id: str
    created_at: datetime
    form_type: str


class SessionSummary(BaseModel):
    session_id: str
    created_at: datetime
    last_event_at: datetime | None = None
    form_type: str
    status: str  # "live" | "closed"
    event_count: int