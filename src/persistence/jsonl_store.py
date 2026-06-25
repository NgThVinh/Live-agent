"""JSONL-on-disk `PersistentStore` implementation.

Layout:
    <dir>/<YYYY-MM-DD>/<session_id>.jsonl

One process-wide drain task. Batches up to `batch_size` events or
`batch_interval_ms` milliseconds, whichever comes first. Disk I/O
runs in a thread executor to keep the event loop unblocked.

Backpressure: `enqueue_*` puts to a bounded `asyncio.Queue`. If the
queue is full, the event is logged and dropped — the hot path never
blocks. Dropped events are counted and surfaced in `health()`.

Resilience: a write exception (disk full, permission denied) logs
and drops the batch. The next batch retries.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.logger import logger
from src.memory.models import MidTermSummary
from src.persistence.store import PersistentEvent, PersistentStore
from src.schemas.form_update import FormUpdate
from src.schemas.transcript import TranscriptSegment


class JSONLStore(PersistentStore):
    """Append-only JSONL audit log. One file per (date, session)."""

    def __init__(
        self,
        *,
        dir: Path,
        queue_capacity: int = 1024,
        batch_size: int = 50,
        batch_interval_ms: int = 250,
    ) -> None:
        self._dir = dir
        self._queue: asyncio.Queue[PersistentEvent] = asyncio.Queue(maxsize=queue_capacity)
        self._batch_size = batch_size
        self._batch_interval = batch_interval_ms / 1000.0
        self._drain_task: asyncio.Task[None] | None = None
        self._stopping = False
        # Health counters — exposed via `health()`.
        self._dropped: int = 0
        self._written: int = 0
        self._write_errors: int = 0
        self._last_flush_at: float | None = None

    # -------- lifecycle --------

    async def start(self) -> None:
        if self._drain_task is not None:
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        self._drain_task = asyncio.create_task(self._drain_loop(), name="persistent-drain")
        logger.info("JSONLStore started at {}", self._dir)

    async def stop(self) -> None:
        self._stopping = True
        if self._drain_task is None:
            return
        self._drain_task.cancel()
        try:
            await self._drain_task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
        self._drain_task = None
        # Final flush: any events still in the queue.
        await self._flush_once()
        logger.info(
            "JSONLStore stopped (written={} dropped={} write_errors={})",
            self._written, self._dropped, self._write_errors,
        )

    # -------- enqueue (non-blocking) --------

    def enqueue_transcript(self, seg: TranscriptSegment) -> None:
        self._enqueue(PersistentEvent(kind="transcript", session_id=seg.session_id, segment=seg))

    def enqueue_summary(self, summary: MidTermSummary) -> None:
        self._enqueue(PersistentEvent(kind="summary", session_id=summary.session_id, summary=summary))

    def enqueue_form_update(self, update: FormUpdate) -> None:
        self._enqueue(PersistentEvent(kind="form_update", session_id=update.session_id, form_update=update))

    def enqueue_user_edit(
        self,
        *,
        session_id: str,
        fields: dict[str, Any],
        y_update_b64: str | None = None,
    ) -> None:
        from src.schemas.form_user_edit import FormUserEdit, FormUserEditEvent

        self._enqueue(PersistentEvent(
            kind="form_user_edit",
            session_id=session_id,
            form_user_edit=FormUserEditEvent(
                session_id=session_id,
                form_user_edit=FormUserEdit(fields=dict(fields)),
            ),
            y_update_b64=y_update_b64,
        ))

    def enqueue_y_snapshot(
        self,
        *,
        session_id: str,
        snapshot_b64: str,
        events_since: int = 0,
    ) -> None:
        self._enqueue(PersistentEvent(
            kind="form_y_snapshot",
            session_id=session_id,
            y_snapshot_b64=snapshot_b64,
            events_since_last_snapshot=events_since,
        ))

    def enqueue_session_close(
        self,
        session_id: str,
        *,
        transcript_count: int,
        summary_count: int,
        last_end_ms: int,
    ) -> None:
        self._enqueue(PersistentEvent(
            kind="session_close",
            session_id=session_id,
            transcript_count=transcript_count,
            summary_count=summary_count,
            last_end_ms=last_end_ms,
        ))

    def _enqueue(self, ev: PersistentEvent) -> None:
        try:
            self._queue.put_nowait(ev)
        except asyncio.QueueFull:
            self._dropped += 1
            if self._dropped % 100 == 1:
                logger.warning(
                    "PersistentStore backpressured (dropped={} queue_capacity={})",
                    self._dropped, self._queue.maxsize,
                )

    # -------- read --------

    async def read_session(self, session_id: str) -> AsyncIterator[PersistentEvent]:
        # Scan all date dirs for the session. Newest first so a caller
        # can break early on a known cutoff. For the POC this is fine;
        # a real backend would index by session_id.
        for date_dir in sorted(self._dir.iterdir(), reverse=True):
            if not date_dir.is_dir():
                continue
            f = date_dir / f"{session_id}.jsonl"
            if not f.exists():
                continue
            # `read_text` is sync — wrap in executor for non-blocking.
            content = await asyncio.get_running_loop().run_in_executor(None, f.read_text)
            for line in content.splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                yield PersistentEvent.model_validate(rec)

    async def read_session_with_offsets(
        self, session_id: str
    ) -> AsyncIterator[tuple[str, PersistentEvent]]:
        """Same as `read_session`, but yields `(offset, event)` tuples.

        The offset is `"<YYYY-MM-DD>/<session_id>/<line_no>"` (1-indexed
        line number within that date+session JSONL file). session_id is
        included so that offsets are globally unique across sessions —
        the SSE handler (Task 7) uses offsets as resume tokens, and
        uniqueness is required so two sessions on the same date cannot
        collide.
        TODO: when the AGUI event bus lands in src/agents/agui_event_bus.py,
        update its `_parse_offset` to split on the new 3-part format.
        """
        for date_dir in sorted(self._dir.iterdir(), reverse=True):
            if not date_dir.is_dir():
                continue
            f = date_dir / f"{session_id}.jsonl"
            if not f.exists():
                continue
            content = await asyncio.get_running_loop().run_in_executor(None, f.read_text)
            date_str = date_dir.name
            for line_no, line in enumerate(content.splitlines(), start=1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                yield f"{date_str}/{session_id}/{line_no}", PersistentEvent.model_validate(rec)

    # -------- drain --------

    async def _drain_loop(self) -> None:
        while not self._stopping:
            batch: list[PersistentEvent] = []
            try:
                # Block for the first event so we don't busy-loop.
                first = await self._queue.get()
                batch.append(first)
            except asyncio.CancelledError:
                return
            # Then collect up to batch_size or batch_interval.
            deadline = time.monotonic() + self._batch_interval
            while len(batch) < self._batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    ev = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(ev)
                except asyncio.TimeoutError:
                    break
            await self._write_batch(batch)

    async def _flush_once(self) -> None:
        if self._queue.empty():
            return
        batch: list[PersistentEvent] = []
        while not self._queue.empty():
            batch.append(self._queue.get_nowait())
        await self._write_batch(batch)

    async def _write_batch(self, batch: list[PersistentEvent]) -> None:
        if not batch:
            return
        # Group by (date, session_id) so we open each file once per batch.
        grouped: dict[tuple[str, str], list[PersistentEvent]] = {}
        for ev in batch:
            date = ev.ts.astimezone(UTC).strftime("%Y-%m-%d")
            grouped.setdefault((date, ev.session_id), []).append(ev)

        def _write() -> None:
            for (date, sid), events in grouped.items():
                day_dir = self._dir / date
                day_dir.mkdir(parents=True, exist_ok=True)
                f = day_dir / f"{sid}.jsonl"
                with f.open("a", encoding="utf-8") as fh:
                    for ev in events:
                        fh.write(ev.model_dump_json())
                        fh.write("\n")

        try:
            await asyncio.get_running_loop().run_in_executor(None, _write)
            self._written += len(batch)
            self._last_flush_at = time.monotonic()
        except Exception as exc:  # noqa: BLE001
            self._write_errors += 1
            logger.opt(exception=exc).warning(
                "JSONLStore write failed (batch_size={} write_errors={})",
                len(batch), self._write_errors,
            )

    # -------- test helpers --------

    def _path_for_test(self) -> Path:
        """Return the path that today's session_close or latest enqueue
        would write to. Tests use this to poll for the file's mtime.
        Only used in tests; do not call from production code."""
        date = datetime.now(UTC).strftime("%Y-%m-%d")
        return self._dir / date / "s1.jsonl"

    def health(self) -> dict[str, object]:
        return {
            "queue_depth": self._queue.qsize(),
            "queue_capacity": self._queue.maxsize,
            "dropped": self._dropped,
            "written": self._written,
            "write_errors": self._write_errors,
            "last_flush_at": self._last_flush_at,
        }