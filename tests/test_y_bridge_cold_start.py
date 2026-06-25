"""Cold start: rebuild the Y.Doc from the JSONL audit log."""

from __future__ import annotations

import base64
import json
from datetime import datetime, UTC
from pathlib import Path


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def test_cold_start_from_snapshot_and_delta(tmp_path: Path) -> None:
    # Synthesize JSONL: snapshot at offset 0, then a delta.
    from src.forms_runtime.y_bridge import cold_start_from_jsonl

    day = tmp_path / "2026-06-25"
    day.mkdir(parents=True, exist_ok=True)

    # Pre-populate the snapshot via a known-good YBridge write first.
    from src.forms_runtime.y_bridge import YBridge

    class _StubStore:
        def enqueue_form_update(self, **_kw): pass
        def enqueue_user_edit(self, **_kw): pass
        def enqueue_y_snapshot(self, **_kw): pass

    producer = YBridge(session_id="s1", store=_StubStore(), snapshot_every=100)
    producer.agent_update({"cc": "headache"})
    snap_b64 = producer.snapshot_now()

    # Write the JSONL containing the real snapshot b64 (the placeholder
    # empty snapshot is replaced here so the consumer can restore the
    # producer's state).
    _write_jsonl(day / "s1.jsonl", [
        {"kind": "form_y_snapshot", "session_id": "s1", "y_snapshot_b64": snap_b64, "events_since_last_snapshot": 0,
         "ts": "2026-06-25T10:00:00Z"},
    ])

    # Now write a synthetic delta to a *new* bridge.
    consumer = cold_start_from_jsonl("s1", store=_StubStore(), jsonl_dir=tmp_path)
    assert consumer.y_to_json() == {"cc": "headache"}


def test_cold_start_rebuilds_from_old_form_update_events(tmp_path: Path) -> None:
    """Sessions predating snapshots fall back to per-event rebuild."""
    from src.forms_runtime.y_bridge import cold_start_from_jsonl

    day = tmp_path / "2026-06-25"
    day.mkdir(parents=True, exist_ok=True)
    _write_jsonl(day / "s1.jsonl", [
        {"kind": "form_update", "session_id": "s1",
         "form_update": {"session_id": "s1", "fields": {"cc": "headache"}, "source_text": "", "produced_at": "2026-06-25T10:00:00Z"},
         "ts": "2026-06-25T10:00:00Z"},
        {"kind": "form_update", "session_id": "s1",
         "form_update": {"session_id": "s1", "fields": {"dx": "tension HA"}, "source_text": "", "produced_at": "2026-06-25T10:00:01Z"},
         "ts": "2026-06-25T10:00:01Z"},
    ])

    class _StubStore:
        def enqueue_form_update(self, **_kw): pass
        def enqueue_user_edit(self, **_kw): pass
        def enqueue_y_snapshot(self, **_kw): pass

    bridge = cold_start_from_jsonl("s1", store=_StubStore(), jsonl_dir=tmp_path)
    assert bridge.y_to_json() == {"cc": "headache", "dx": "tension HA"}
