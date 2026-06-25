"""Per-session Y.Doc + observer fan-out to the JSONL audit log.

Owns one `pycrdt.Doc` per session. The doc's top-level Y.Map named
'form' holds the form fields. Every change to the map triggers an
observer that:
  1. Logs a `form_update` (agent) or `form_user_edit` (user) event
     to the JSONL, including the Y.Doc delta as base64.
  2. Increments an event counter; every `snapshot_every` events, takes
     `Y.encode_state_as_update(...)` and writes a `form_y_snapshot`.
  3. (Caller wires) AG-UI bus + y-websocket relay fan-out.

Conflict detection is a separate observer on the same Y.Doc, see
`conflict.ConflictDetector`.
"""

from __future__ import annotations

import base64
from typing import Any, Protocol

from pycrdt import Doc, Map


class _StoreProto(Protocol):
    def enqueue_form_update(self, *, session_id: str, fields: dict, source_text: str, y_update_b64: str | None = None) -> None: ...
    def enqueue_user_edit(self, *, session_id: str, fields: dict, y_update_b64: str | None = None) -> None: ...
    def enqueue_y_snapshot(self, *, session_id: str, snapshot_b64: str, events_since: int) -> None: ...


class YBridge:
    def __init__(self, *, session_id: str, store: _StoreProto, snapshot_every: int = 25) -> None:
        self.session_id = session_id
        self._store = store
        self._snapshot_every = snapshot_every
        self._events_since_snapshot = 0
        self._doc = Doc()
        self._form: Map = self._doc.get("form", type=Map)
        self._snapshot_b64: str = ""

    # --- reads ---

    def y_to_json(self) -> dict[str, Any]:
        """Snapshot the form map as a plain dict. Read-only."""
        return dict(self._form)

    # --- writes ---

    def _state_b64(self) -> str:
        """Encode the full document state as base64 (restorable)."""
        return base64.b64encode(bytes(self._doc.get_update())).decode("ascii")

    def agent_update(self, fields: dict[str, Any], source_text: str = "") -> None:
        """Apply a dict of fields written by the agent. One Y.Doc transaction
        so observers see all changes atomically."""
        clean = {k: v for k, v in fields.items() if v is not None}
        if not clean:
            return
        with self._doc.transaction():
            for k, v in clean.items():
                self._form[k] = v
        self._store.enqueue_form_update(
            session_id=self.session_id,
            fields=clean,
            source_text=source_text,
            y_update_b64=self._state_b64(),
        )
        self._maybe_snapshot()

    def user_edit(self, fields: dict[str, Any]) -> None:
        """Apply a user write. Same as agent_update but logs a different event kind."""
        clean = {k: v for k, v in fields.items() if v is not None}
        if not clean:
            return
        with self._doc.transaction():
            for k, v in clean.items():
                self._form[k] = v
        self._store.enqueue_user_edit(
            session_id=self.session_id,
            fields=clean,
            y_update_b64=self._state_b64(),
        )
        self._maybe_snapshot()

    # --- snapshots ---

    def snapshot_now(self) -> str:
        """Take a snapshot, return its base64 encoding. Also logs it."""
        b64 = self._state_b64()
        self._snapshot_b64 = b64
        self._store.enqueue_y_snapshot(
            session_id=self.session_id,
            snapshot_b64=b64,
            events_since=self._events_since_snapshot,
        )
        self._events_since_snapshot = 0
        return b64

    def restore_from_snapshot(self, snapshot_b64: str) -> None:
        """Replace the in-memory Y.Doc state with a previously-taken snapshot.

        Cold start: read the latest snapshot from JSONL, hand it here.
        Subsequent `form_update` / `form_user_edit` deltas in JSONL
        are applied as separate writes to the bridge by the SSE/WS
        handler (out of scope for this module).
        """
        self._doc = Doc()
        if snapshot_b64:
            self._doc.apply_update(base64.b64decode(snapshot_b64))
        self._form = self._doc.get("form", type=Map)
        self._snapshot_b64 = snapshot_b64
        self._events_since_snapshot = 0

    def _maybe_snapshot(self) -> None:
        self._events_since_snapshot += 1
        if self._events_since_snapshot >= self._snapshot_every:
            self.snapshot_now()


# --- registry on app.state ---

_bridges: dict[str, YBridge] = {}


def get_or_create_bridge(
    session_id: str, *, store: _StoreProto, snapshot_every: int = 25
) -> YBridge:
    """Get or create the per-session YBridge. Stored in a process-wide
    dict on `app.state.y_bridges` (wired in app.py lifespan)."""
    if session_id not in _bridges:
        _bridges[session_id] = YBridge(
            session_id=session_id, store=store, snapshot_every=snapshot_every,
        )
    return _bridges[session_id]


def drop_bridge(session_id: str) -> None:
    _bridges.pop(session_id, None)