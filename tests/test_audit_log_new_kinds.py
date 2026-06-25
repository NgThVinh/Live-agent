"""Audit log: form_user_edit + form_y_snapshot + y_update_b64 on form_update."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.mark.asyncio
async def test_enqueue_user_edit_round_trip(tmp_path: Path) -> None:
    from src.persistence import JSONLStore
    from src.schemas.form_user_edit import FormUserEdit, FormUserEditEvent

    store = JSONLStore(dir=tmp_path, queue_capacity=10, batch_size=1, batch_interval_ms=10)
    await store.start()
    try:
        store.enqueue_user_edit(
            session_id="s1",
            fields={"chief_complaint": "headache for 3 days"},
            y_update_b64="YWJj",
        )
        await store.stop()
    finally:
        pass  # stop() called above

    # Read the JSONL back.
    day_dir = next((d for d in tmp_path.iterdir() if d.is_dir()), None)
    assert day_dir is not None
    line = (day_dir / "s1.jsonl").read_text(encoding="utf-8").strip()
    rec = json.loads(line)
    assert rec["kind"] == "form_user_edit"
    assert rec["session_id"] == "s1"
    assert rec["form_user_edit"]["form_user_edit"]["fields"]["chief_complaint"] == "headache for 3 days"
    assert rec["y_update_b64"] == "YWJj"


@pytest.mark.asyncio
async def test_enqueue_y_snapshot_round_trip(tmp_path: Path) -> None:
    from src.persistence import JSONLStore

    store = JSONLStore(dir=tmp_path, queue_capacity=10, batch_size=1, batch_interval_ms=10)
    await store.start()
    store.enqueue_y_snapshot(
        session_id="s1", snapshot_b64="c25hcHNob3Q=", events_since=7
    )
    await store.stop()

    day_dir = next((d for d in tmp_path.iterdir() if d.is_dir()), None)
    assert day_dir is not None
    rec = json.loads((day_dir / "s1.jsonl").read_text(encoding="utf-8").strip())
    assert rec["kind"] == "form_y_snapshot"
    assert rec["y_snapshot_b64"] == "c25hcHNob3Q="
    assert rec["events_since_last_snapshot"] == 7


def test_form_update_y_update_b64_optional() -> None:
    """Old code paths emit FormUpdate without y_update_b64 — keep that working."""
    from src.schemas.form_update import FormUpdate

    fu = FormUpdate(session_id="s1", fields={"x": "y"}, source_text="")
    assert fu.y_update_b64 is None