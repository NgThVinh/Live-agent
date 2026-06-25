"""Wire type for the incremental FormExtractionWorker output.

`FormUpdate` is what the UI listens for on the `form_update.*` topic and
uses to auto-fill the Outpatient Examination Form. The `fields` dict is
intentionally flat (string key → string OR list of strings) so the
frontend can render any subset of form columns without needing to know
about the agent's Pydantic schema ahead of time.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


class FormUpdate(BaseModel):
    """An incremental patch to the outpatient examination form."""

    session_id: str
    fields: dict[str, Any] = Field(
        default_factory=dict,
        description="key → value (str or list[str]) pairs to merge into the form",
    )
    source_text: str = Field("", description="The transcript snippet that produced this update")
    produced_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    # base64 of the Y.Doc delta this update produced. Optional for
    # back-compat with events emitted before ypy landed; cold-start
    # replay rebuilds the Y.Doc by applying each event's `fields`
    # in order when the delta is missing.
    y_update_b64: str | None = None