"""JSONLStore — happy path.

The store batches enqueues and writes to disk on a background task.
We drive the test by enqueuing, awaiting the background drain,
then reading back.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path

from src.persistence.jsonl_store import JSONLStore
from src.schemas.form_update import FormUpdate
from src.schemas.transcript import TranscriptSegment


def _seg(sid: str, text: str, end_ms: int = 500) -> TranscriptSegment:
    return TranscriptSegment(
        session_id=sid, speaker="SPEAKER_00", text=text,
        start_ms=0, end_ms=end_ms,
    )


async def _drain(store: JSONLStore) -> None:
    """Wait for the background drain to flush everything currently queued."""
    # Spin briefly: the drain runs every `batch_interval_ms` ms and on
    # batch_size events. We poll until the queue is empty AND the file
    # mtime stops advancing.
    prev_mtime = 0.0
    for _ in range(200):
        if store._queue.empty() and store._drain_task is not None:  # type: ignore[attr-defined]
            try:
                mtime = store._path_for_test().stat().st_mtime  # type: ignore[attr-defined]
            except FileNotFoundError:
                mtime = 0.0
            if mtime >= prev_mtime and mtime > 0.0:
                return
            prev_mtime = mtime
        await asyncio.sleep(0.01)


async def test_enqueue_writes_transcript_to_disk(tmp_path: Path) -> None:
    store = JSONLStore(dir=tmp_path, batch_interval_ms=10)
    await store.start()
    try:
        store.enqueue_transcript(_seg("s1", "hello world"))
        await _drain(store)

        path = tmp_path / _today_dir() / "s1.jsonl"
        assert path.exists()
        lines = path.read_text().strip().splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["kind"] == "transcript"
        assert rec["session_id"] == "s1"
        assert rec["segment"]["text"] == "hello world"
    finally:
        await store.stop()


async def test_enqueue_writes_form_update_to_disk(tmp_path: Path) -> None:
    store = JSONLStore(dir=tmp_path, batch_interval_ms=10)
    await store.start()
    try:
        update = FormUpdate(session_id="s1", fields={"bp": "120/80"}, source_text="...")
        store.enqueue_form_update(update)
        await _drain(store)

        path = tmp_path / _today_dir() / "s1.jsonl"
        lines = path.read_text().strip().splitlines()
        rec = json.loads(lines[0])
        assert rec["kind"] == "form_update"
        assert rec["form_update"]["fields"] == {"bp": "120/80"}
    finally:
        await store.stop()


async def test_enqueue_session_close_writes_counters(tmp_path: Path) -> None:
    store = JSONLStore(dir=tmp_path, batch_interval_ms=10)
    await store.start()
    try:
        store.enqueue_session_close("s1", transcript_count=7, summary_count=2, last_end_ms=90000)
        await _drain(store)

        path = tmp_path / _today_dir() / "s1.jsonl"
        rec = json.loads(path.read_text().strip())
        assert rec["kind"] == "session_close"
        assert rec["transcript_count"] == 7
        assert rec["summary_count"] == 2
        assert rec["last_end_ms"] == 90000
    finally:
        await store.stop()


async def test_read_session_yields_events_in_order(tmp_path: Path) -> None:
    store = JSONLStore(dir=tmp_path, batch_interval_ms=10)
    await store.start()
    try:
        store.enqueue_transcript(_seg("s1", "first"))
        store.enqueue_transcript(_seg("s1", "second", end_ms=1000))
        store.enqueue_session_close("s1", transcript_count=2, summary_count=0, last_end_ms=1000)
        await _drain(store)

        events = [ev async for ev in store.read_session("s1")]
        assert [e.kind for e in events] == ["transcript", "transcript", "session_close"]
        assert events[0].segment.text == "first"
        assert events[1].segment.text == "second"
        assert events[2].transcript_count == 2
    finally:
        await store.stop()


def _today_dir() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d")