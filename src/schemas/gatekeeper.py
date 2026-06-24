"""Wire types for the Semantic Gatekeeper.

The Gatekeeper holds low-value transcript segments in a per-session
buffer and only releases them — concatenated — when the buffer crosses
a clinical-relevance threshold. The release is a single
`GatekeeperRelease` payload that the Extractor worker consumes.
"""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field

from src.schemas.transcript import TranscriptSegment


class GatekeeperRelease(BaseModel):
    """A flushed gatekeeper buffer, ready for LLM extraction."""

    session_id: str
    text: str = Field(..., description="Concatenated text of all released segments")
    released_segments: list[TranscriptSegment] = Field(
        default_factory=list,
        description="The transcript segments that were held and just released",
    )
    released_at: datetime = Field(default_factory=lambda: datetime.now(UTC))