"""`PersistentStore` protocol + `PersistentEvent` wire model.

The persistent store is an audit log of everything that flowed
through the scribe pipeline. It is best-effort fire-and-forget: the
hot path calls `enqueue_*` and returns; a background drain task
batches events and writes them to JSONL on disk. Failures (disk
full, permission denied) are logged and dropped — the pipeline
keeps running.

The protocol is what `FormExtractionWorker` and `SessionBridge` depend
on. Today only the JSONL backend is wired in; a future Postgres /
S3 backend implements the same protocol.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from src.memory.models import MidTermSummary
from src.schemas.form_update import FormUpdate
from src.schemas.form_user_edit import FormUserEditEvent
from src.schemas.transcript import TranscriptSegment

EventKind = Literal[
    "transcript", "summary", "form_update", "form_user_edit",
    "form_y_snapshot", "session_close",
]


class PersistentEvent(BaseModel):
    """One line of the JSONL audit log.

    Discriminated by `kind`. The shape is intentionally flat per kind
    so the JSONL can be inspected with `jq` and replayed without
    needing to know the in-process Pydantic types.
    """

    kind: EventKind
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    session_id: str

    # Kind-specific payloads. Exactly one is set per event; Pydantic
    # does not enforce this — we trust the producer.
    segment: TranscriptSegment | None = None
    summary: MidTermSummary | None = None
    form_update: FormUpdate | None = None
    form_user_edit: FormUserEditEvent | None = None

    # Y.Doc attachments — present on form_update and form_user_edit
    # (deltas), and on form_y_snapshot (full state snapshot).
    y_update_b64: str | None = None
    y_snapshot_b64: str | None = None
    events_since_last_snapshot: int | None = None

    # `session_close` fields.
    transcript_count: int | None = None
    summary_count: int | None = None
    last_end_ms: int | None = None


@runtime_checkable
class PersistentStore(Protocol):
    """Append-only audit log interface. Implementations: JSONLStore."""

    async def start(self) -> None: ...
    async def stop(self) -> None: ...

    # Non-blocking enqueues. Each returns immediately. The implementation
    # is responsible for backpressure (drop-on-full) and error isolation
    # (log-and-drop on write failure).
    def enqueue_transcript(self, seg: TranscriptSegment) -> None: ...
    def enqueue_summary(self, summary: MidTermSummary) -> None: ...
    def enqueue_form_update(self, update: FormUpdate) -> None: ...
    def enqueue_user_edit(
        self,
        *,
        session_id: str,
        fields: dict,
        y_update_b64: str | None = None,
    ) -> None: ...
    def enqueue_y_snapshot(
        self,
        *,
        session_id: str,
        snapshot_b64: str,
        events_since: int = 0,
    ) -> None: ...
    def enqueue_session_close(
        self,
        session_id: str,
        *,
        transcript_count: int,
        summary_count: int,
        last_end_ms: int,
    ) -> None: ...

    # Read-only history (used by the dashboard). Streams the events in
    # append order across all date buckets.
    def read_session(self, session_id: str) -> AsyncIterator[PersistentEvent]: ...

    def read_session_with_offsets(
        self, session_id: str
    ) -> AsyncIterator[tuple[str, "PersistentEvent"]]: ...
