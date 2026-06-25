"""YBridge: per-session Y.Doc + observer fan-out to JSONL."""

from __future__ import annotations

from pathlib import Path

from src.forms_runtime.conflict import ConflictDetector, ConflictInfo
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


def test_bridge_get_state_bytes_returns_restoreable_update() -> None:
    """`get_state_bytes()` is the payload the y-websocket endpoint
    sends to a connecting client. It MUST be a real Y.Doc update —
    applying it to a fresh peer Y.Doc reproduces the form state.

    Regression for the bug where the endpoint sent `get_state()`
    (state vector — a tiny version-marker blob) instead. Sending
    the state vector left the client with an empty Y.Doc and the
    FORM tab rendered blank fields.
    """
    from pycrdt import Doc, Map

    store = _StubStore()
    bridge = YBridge(session_id="s1", store=store, snapshot_every=100)
    bridge.agent_update({"chief_complaint": "headache"})
    bridge.agent_update({"symptoms": "fever"})

    # Bootstrap a fresh peer Y.Doc from the bridge's payload.
    peer = Doc()
    peer.get("form", type=Map)
    peer.apply_update(bridge.get_state_bytes())
    assert peer.get("form", type=Map).to_py() == {
        "chief_complaint": "headache",
        "symptoms": "fever",
    }


def test_bridge_fires_on_conflict_when_user_overwrites_agent() -> None:
    """Production wiring: a real `ConflictDetector` + `on_conflict`
    callback attached to the bridge must surface divergent
    user-overwrites-agent writes as a `ConflictInfo`.

    The agent writes a field, the user overwrites it with a different
    value, and the bridge forwards the resulting conflict to the
    callback. This is the exact code path the lifespan uses to push
    `FormConflictEvent`s onto the AG-UI bus.
    """
    store = _StubStore()
    detector = ConflictDetector()
    captured: list[ConflictInfo] = []
    bridge = YBridge(
        session_id="s1",
        store=store,
        snapshot_every=100,
        conflict_detector=detector,
        on_conflict=captured.append,
    )

    # Step 1: agent writes the field.
    bridge.agent_update({"chief_complaint": "headache"})
    assert captured == []  # No conflict yet — first write.

    # Step 2: user overwrites with a different value.
    bridge.user_edit({"chief_complaint": "chest pain"})

    # Exactly one conflict surfaced.
    assert len(captured) == 1
    info = captured[0]
    assert isinstance(info, ConflictInfo)
    assert info.field == "chief_complaint"
    assert info.agent_value == "headache"
    assert info.user_value == "chest pain"
    # Timestamps are monotonic floats; we don't assert equality.
    assert info.agent_ts > 0
    assert info.user_ts >= info.agent_ts


def test_bridge_no_conflict_callback_is_silent() -> None:
    """Constructing a bridge without a callback must not raise —
    writes succeed, no callbacks are invoked."""
    store = _StubStore()
    bridge = YBridge(session_id="s1", store=store, snapshot_every=100)
    bridge.agent_update({"cc": "headache"})
    bridge.user_edit({"cc": "chest pain"})  # divergent but no detector
    assert bridge.y_to_json() == {"cc": "chest pain"}


# --- live subscribers (form-collab fan-out) -----------------------------
#
# The y-websocket endpoint registers a sender keyed on the
# WebSocket; extraction-worker `agent_update` writes must fan out
# to those subscribers so the FORM tab updates live.


def test_bridge_subscriber_receives_agent_update_delta() -> None:
    """An `agent_update(...)` write must reach every registered
    subscriber as a binary delta. This is the path the FORM tab
    uses to render fields while the worker is still running."""
    store = _StubStore()
    bridge = YBridge(session_id="s1", store=store, snapshot_every=100)
    received: list[bytes] = []
    bridge.subscribe("client-a", received.append)
    bridge.subscribe("client-b", received.append)

    bridge.agent_update({"chief_complaint": "headache"})

    # Both clients received the same delta bytes.
    assert len(received) == 2
    assert all(isinstance(b, (bytes, bytearray)) and len(b) > 0 for b in received)
    assert received[0] == received[1]


def test_bridge_subscriber_receives_user_edit_delta() -> None:
    """`user_edit(...)` writes are also fanned out — the path the
    y-websocket endpoint uses to broadcast one client's edit to the
    other connected clients."""
    store = _StubStore()
    bridge = YBridge(session_id="s1", store=store, snapshot_every=100)
    received: list[bytes] = []
    bridge.subscribe("client-a", received.append)

    bridge.user_edit({"bp_systolic": 120})

    assert len(received) == 1
    assert len(received[0]) > 0


def test_bridge_subscriber_skipped_on_external_update() -> None:
    """`apply_external_update(..., skip=client)` must NOT echo the
    delta back to the originating subscriber (that would loop)."""
    store = _StubStore()
    bridge = YBridge(session_id="s1", store=store, snapshot_every=100)
    received_a: list[bytes] = []
    received_b: list[bytes] = []
    bridge.subscribe("client-a", received_a.append)
    bridge.subscribe("client-b", received_b.append)

    # Make a real update on a separate doc to simulate the inbound
    # client payload. An empty `get_update()` on an untouched doc
    # produces no delta, so the observer wouldn't fire.
    from pycrdt import Doc, Map
    peer = Doc()
    peer_map = peer.get("form", type=Map)
    peer_map["chief_complaint"] = "headache"
    incoming = bytes(peer.get_update())

    bridge.apply_external_update(incoming, skip="client-a")

    assert received_a == []
    assert len(received_b) == 1
    # And the doc state converged.
    assert bridge.y_to_json() == {"chief_complaint": "headache"}


def test_bridge_unsubscribe_stops_delivery() -> None:
    """An unsubscribed id receives no further updates, and a stale
    skip-set entry is cleaned up by `unsubscribe` itself."""
    store = _StubStore()
    bridge = YBridge(session_id="s1", store=store, snapshot_every=100)
    received: list[bytes] = []
    bridge.subscribe("client-x", received.append)
    bridge.unsubscribe("client-x")

    bridge.agent_update({"a": 1})
    assert received == []


def test_bridge_subscriber_callback_exception_does_not_break_others() -> None:
    """A misbehaving subscriber (e.g. a closed WebSocket) must not
    prevent the delta from reaching the other subscribers."""
    store = _StubStore()
    bridge = YBridge(session_id="s1", store=store, snapshot_every=100)
    received: list[bytes] = []

    def boom(_delta: bytes) -> None:
        raise RuntimeError("ws closed")

    bridge.subscribe("bad", boom)
    bridge.subscribe("good", received.append)

    bridge.agent_update({"a": 1})

    # The good subscriber still got the delta.
    assert len(received) == 1


def test_bridge_restore_from_snapshot_reattaches_observer() -> None:
    """After `restore_from_snapshot` swaps the underlying Y.Doc,
    new writes must still fan out to subscribers. (Without
    re-registration the observer stays bound to the old, discarded
    doc and silently no-ops.)"""
    store = _StubStore()
    bridge = YBridge(session_id="s1", store=store, snapshot_every=100)
    received: list[bytes] = []
    bridge.subscribe("client-a", received.append)

    # Force a snapshot so we have bytes to restore from.
    bridge.agent_update({"cc": "headache"})
    snap = bridge.snapshot_now()
    received.clear()  # the agent_update above fired the observer

    # Now swap to a fresh doc and restore.
    bridge.restore_from_snapshot(snap)
    received.clear()

    # A subsequent write must still be observed.
    bridge.agent_update({"cc": "chest pain"})
    assert len(received) == 1
    assert len(received[0]) > 0
