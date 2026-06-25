"""YBridge: per-session Y.Doc + observer fan-out to JSONL."""

from __future__ import annotations

from pathlib import Path

from src.forms_runtime.y_bridge import YBridge


class _StubStore:
    """Captures enqueue calls so tests can assert them."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def enqueue_form_update(self, *, session_id, fields, source_text, y_update_b64=None):
        self.events.append(("form_update", {"session_id": session_id, "fields": dict(fields), "y_update_b64": y_update_b64}))

    def enqueue_user_edit(self, *, session_id, fields, y_update_b64=None):
        self.events.append(("form_user_edit", {"session_id": session_id, "fields": dict(fields), "y_update_b64": y_update_b64}))

    def enqueue_y_snapshot(self, *, session_id, snapshot_b64, events_since):
        self.events.append(("form_y_snapshot", {"session_id": session_id, "events_since": events_since}))


def test_bridge_writes_to_y_doc_and_logs_to_store() -> None:
    store = _StubStore()
    bridge = YBridge(session_id="s1", store=store, snapshot_every=100)  # noqa: F841

    bridge.agent_update({"chief_complaint": "headache"})
    snapshot = bridge.y_to_json()
    assert snapshot == {"chief_complaint": "headache"}
    # And the store got a form_update event.
    kinds = [e[0] for e in store.events]
    assert "form_update" in kinds


def test_bridge_user_edit_logs_user_event() -> None:
    store = _StubStore()
    bridge = YBridge(session_id="s1", store=store, snapshot_every=100)

    bridge.user_edit({"chief_complaint": "headache for 3d"})
    assert bridge.y_to_json() == {"chief_complaint": "headache for 3d"}
    kinds = [e[0] for e in store.events]
    assert "form_user_edit" in kinds


def test_bridge_snapshot_cadence(tmp_path: Path) -> None:
    store = _StubStore()
    # Snapshot every 2 events so we don't have to write 25 in a test.
    bridge = YBridge(session_id="s1", store=store, snapshot_every=2)

    bridge.agent_update({"a": "1"})
    bridge.user_edit({"b": "2"})
    # After 2 events we should have a snapshot enqueued.
    snap_events = [e for e in store.events if e[0] == "form_y_snapshot"]
    assert len(snap_events) == 1


def test_bridge_round_trip_via_state_update() -> None:
    """Two bridges on the same Y.Doc state converge via state vectors
    — not a full CRDT test, just that .to_json reflects every write."""
    store = _StubStore()
    bridge = YBridge(session_id="s1", store=store, snapshot_every=100)
    bridge.agent_update({"cc": "headache", "dx": "tension HA"})
    bridge.user_edit({"cc": "headache for 3 days"})
    state = bridge.y_to_json()
    assert state == {"cc": "headache for 3 days", "dx": "tension HA"}


def test_bridge_cold_start_from_snapshot() -> None:
    """Rebuild a Y.Doc from a previously-taken snapshot + post-snapshot delta."""
    store = _StubStore()
    bridge_a = YBridge(session_id="s1", store=store, snapshot_every=100)
    bridge_a.agent_update({"cc": "headache", "dx": "tension HA"})
    # Force a snapshot manually (without going through the cadence).
    bridge_a.snapshot_now()
    snapshot_b64 = bridge_a._snapshot_b64  # internal; OK in tests

    # Build a fresh bridge with the same session, restore from snapshot.
    bridge_b = YBridge(session_id="s1", store=_StubStore(), snapshot_every=100)
    bridge_b.restore_from_snapshot(snapshot_b64)
    assert bridge_b.y_to_json() == {"cc": "headache", "dx": "tension HA"}