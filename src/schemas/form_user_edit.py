"""User-driven form edit event for the audit log."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class FormUserEdit(BaseModel):
    """A user-initiated form field change.

    The actual change is also stored on the Y.Doc; this event is the
    durable record for the audit log. The agent's `FormUpdate` is the
    parallel record for agent-driven changes.
    """

    author: Literal["user"] = "user"
    fields: dict[str, Any] = Field(default_factory=dict)
    produced_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
