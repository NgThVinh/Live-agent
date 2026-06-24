"""JSONL offset tracking on read."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from src.persistence.jsonl_store import JSONLStore
from src.persistence.store import PersistentEvent
from src.schemas.form_update import FormUpdate
from src.schemas.transcript import TranscriptSegment


async def _wait_for_write(store: JSONLStore, expected_count: int, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)
        await store._flush_once()  # type: ignore[attr-defined]
        if store._written >= expected_count:  # type: ignore[attr-defined]
            return
    raise AssertionError(f"Timeout waiting for {expected_count} writes; have {store._written}")  # type: ignore[attr-defined]


@pytest.fixture
async def store(tmp_path: Path) -> JSONLStore:
    s = JSONLStore(dir=tmp_path / "data")
    await s.start()
    yield s
    await s.stop()


async def test_offsets_are_monotonic_per_session(store: JSONLStore) -> None:
    store.enqueue_transcript(TranscriptSegment(
        session_id="s1", speaker="doctor", text="hi", start_ms=0, end_ms=1000,
    ))
    store.enqueue_form_update(FormUpdate(session_id="s1", fields={"a": "b"}))
    await _wait_for_write(store, 2)

    offsets = [off async for off, _ in store.read_session_with_offsets("s1")]
    # offsets look like "2026-06-24/1", "2026-06-24/2"
    assert len(offsets) == 2
    assert offsets[0].endswith("/1")
    assert offsets[1].endswith("/2")


async def test_offset_yields_match_events(store: JSONLStore) -> None:
    store.enqueue_transcript(TranscriptSegment(
        session_id="s1", speaker="doctor", text="hi", start_ms=0, end_ms=1000,
    ))
    await _wait_for_write(store, 1)

    async for offset, event in store.read_session_with_offsets("s1"):
        assert offset.startswith("2026-")
        assert event.kind == "transcript"
        assert event.session_id == "s1"


async def test_offset_filter_by_session(store: JSONLStore) -> None:
    store.enqueue_transcript(TranscriptSegment(
        session_id="s1", speaker="doctor", text="hi", start_ms=0, end_ms=1000,
    ))
    store.enqueue_transcript(TranscriptSegment(
        session_id="s2", speaker="patient", text="hello", start_ms=0, end_ms=1000,
    ))
    await _wait_for_write(store, 2)

    s1_offsets = [off async for off, _ in store.read_session_with_offsets("s1")]
    s2_offsets = [off async for off, _ in store.read_session_with_offsets("s2")]
    assert len(s1_offsets) == 1
    assert len(s2_offsets) == 1
    assert s1_offsets[0] != s2_offsets[0]


async def test_read_session_still_works_without_offsets(store: JSONLStore) -> None:
    """Existing read_session contract is preserved."""
    store.enqueue_transcript(TranscriptSegment(
        session_id="s1", speaker="doctor", text="hi", start_ms=0, end_ms=1000,
    ))
    await _wait_for_write(store, 1)

    events = [ev async for ev in store.read_session("s1")]
    assert len(events) == 1
    assert events[0].kind == "transcript"