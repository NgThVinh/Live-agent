"""Per-session Y.Doc + observer fan-out to the JSONL audit log.

Owns one `pycrdt.Doc` per session. The doc's top-level Y.Map named
'form' holds the form fields. Every change to the map triggers an
observer that:
  1. Logs a `form_update` (agent) or `form_user_edit` (user) event
     to the JSONL, including the Y.Doc delta as base64.
  2. Increments an event counter; every `snapshot_every` events, takes
     `Y.encode_state_as_update(...)` and writes a `form_y_snapshot`.
  3. (Caller wires) AG-UI bus + y-websocket relay fan-out.

Conflict detection is wired directly on the bridge: every field
written by either author is recorded with a `ConflictDetector`, and
any resulting `ConflictInfo` is forwarded to an `on_conflict`
callback. The bus-side hook (`AGUIEventBus.on_form_conflict`) is
wired by the lifespan.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol

from pycrdt import Doc, Map

from src.forms_runtime.conflict import ConflictDetector, ConflictInfo


class _StoreProto(Protocol):
    def enqueue_form_update(self, *, session_id: str, fields: dict, source_text: str, y_update_b64: str | None = None) -> None: ...
    def enqueue_user_edit(self, *, session_id: str, fields: dict, y_update_b64: str | None = None) -> None: ...
    def enqueue_y_snapshot(self, *, session_id: str, snapshot_b64: str, events_since: int) -> None: ...


ConflictCallback = Callable[[ConflictInfo], None]


class YBridge:
    def __init__(
        self,
        *,
        session_id: str,
        store: _StoreProto,
        snapshot_every: int = 25,
        conflict_detector: ConflictDetector | None = None,
        on_conflict: ConflictCallback | None = None,
    ) -> None:
        self.session_id = session_id
        self._store = store
        self._snapshot_every = snapshot_every
        self._events_since_snapshot = 0
        self._doc = Doc()
        self._form: Map = self._doc.get("form", type=Map)
        self._snapshot_b64: str = ""
        # Conflict detection is OPTIONAL: tests and direct bridge
        # construction pass neither `conflict_detector` nor
        # `on_conflict`. The lifespan wires both when constructing the
        # production bridge so conflicts surface as AG-UI events.
        self._conflict_detector = conflict_detector
        self._on_conflict = on_conflict

    # --- reads ---

    def y_to_json(self) -> dict[str, Any]:
        """Snapshot the form map as a plain dict. Read-only."""
        return dict(self._form)

    # --- writes ---

    def _state_b64(self) -> str:
        """Encode the full document state as base64 (restorable)."""
        return base64.b64encode(bytes(self._doc.get_update())).decode("ascii")

    def _record_conflicts(self, fields: dict[str, Any], *, author: str) -> None:
        """For each field written, ask the detector if this is a
        cross-author divergent write. If so, fire `on_conflict`.

        No-op when the bridge was constructed without a detector /
        callback — tests and ad-hoc callers don't need this surface.
        """
        if self._conflict_detector is None or self._on_conflict is None:
            return
        for field, value in fields.items():
            info = self._conflict_detector.record(field, value, author=author)  # type: ignore[arg-type]
            if info is not None:
                self._on_conflict(info)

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
        # Conflict check happens AFTER the JSONL write so the audit
        # log is always authoritative, even when the conflict callback
        # is wired to a slow subscriber.
        self._record_conflicts(clean, author="agent")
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
        self._record_conflicts(clean, author="user")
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

    async def load_initial_state_from_jsonl(self, store: object) -> None:
        """Cold-start loader: walk the JSONL audit log, take the most
        recent `form_y_snapshot` for this session, then replay any
        subsequent `form_update` / `form_user_edit` deltas on top.

        Idempotent: calling twice is a no-op if the doc already has the
        most recent state. Used by the y-websocket endpoint in Task 7
        so a fresh client reconnect sees prior agent writes.
        """
        # The store protocol exposes an async iterator over events.
        read = getattr(store, "read_session", None)
        if read is None:
            return
        # First pass: find the latest snapshot AND collect every event
        # (we need all events so we can apply post-snapshot deltas in
        # the correct order). Events are read newest-first by the store.
        latest_snapshot: str | None = None
        events_newest_first: list[object] = []
        async for ev in read(self.session_id):
            events_newest_first.append(ev)
            snap = getattr(ev, "y_snapshot_b64", None)
            kind = getattr(ev, "kind", None)
            if kind == "form_y_snapshot" and snap:
                # Newest-first; first hit wins.
                latest_snapshot = latest_snapshot or snap

        # Apply snapshot first (replaces in-memory state).
        if latest_snapshot:
            self.restore_from_snapshot(latest_snapshot)

        # Replay older → newer so deltas land in causal order.
        for ev in reversed(events_newest_first):
            kind = getattr(ev, "kind", None)
            if kind not in ("form_update", "form_user_edit"):
                continue
            update_b64 = getattr(ev, "y_update_b64", None)
            if not update_b64:
                continue
            # If we found a snapshot, every event older than it has
            # already been baked into the snapshot — skip them.
            # `events_since_last_snapshot` on the snapshot event tells
            # us how many events back to skip. For simplicity we replay
            # every delta; `apply_update` is a no-op for already-applied
            # bytes, so the cost is small.
            try:
                self._doc.apply_update(base64.b64decode(update_b64))
            except Exception:  # noqa: BLE001
                # A malformed delta (corrupted JSONL line) shouldn't
                # break the cold-start path; the live observer will
                # keep going on the in-process doc.
                continue

    def _maybe_snapshot(self) -> None:
        self._events_since_snapshot += 1
        if self._events_since_snapshot >= self._snapshot_every:
            self.snapshot_now()


# --- cold start ---


def cold_start_from_jsonl(
    session_id: str, *, store: "_StoreProto", jsonl_dir: Path, snapshot_every: int = 25
) -> "YBridge":
    """Rebuild a session's Y.Doc state from the JSONL audit log.

    Strategy:
      1. Walk every `<jsonl_dir>/<YYYY-MM-DD>/<sid>.jsonl`.
      2. Find the newest `form_y_snapshot`. If found, restore the Y.Doc
         from it and apply any post-snapshot deltas (events whose ts
         is after the snapshot's ts).
      3. If no snapshot, fall back to replaying every `form_update`
         event in chronological order — this is the path for sessions
         that started before the snapshot feature landed.
    """
    bridge = YBridge(session_id=session_id, store=store, snapshot_every=snapshot_every)
    snapshot_line: tuple[datetime, str] | None = None
    later: list[tuple[datetime, str]] = []
    older: list[tuple[datetime, dict]] = []  # for the no-snapshot fallback

    if jsonl_dir.is_dir():
        for day_dir in sorted(jsonl_dir.iterdir()):
            f = day_dir / f"{session_id}.jsonl"
            if not f.exists():
                continue
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                ts = datetime.fromisoformat(rec["ts"].replace("Z", "+00:00"))
                if rec["kind"] == "form_y_snapshot":
                    if snapshot_line is None or ts > snapshot_line[0]:
                        snapshot_line = (ts, rec["y_snapshot_b64"])
                elif snapshot_line is None and rec["kind"] == "form_update":
                    older.append((ts, rec["form_update"]))
                elif rec["kind"] in ("form_update", "form_user_edit") and snapshot_line is not None:
                    payload = rec.get("form_update") or rec.get("form_user_edit", {}).get("form_user_edit", {})
                    delta_b64 = rec.get("y_update_b64")
                    if delta_b64:
                        later.append((ts, delta_b64))

    if snapshot_line is not None:
        bridge.restore_from_snapshot(snapshot_line[1])
        for _ts, delta_b64 in sorted(later):
            bridge._doc.apply_update(base64.b64decode(delta_b64))
    else:
        # No-snapshot fallback: replay each form_update's fields.
        for _ts, fu in sorted(older):
            fields = fu.get("fields", {})
            if fields:
                with bridge._doc.transaction():
                    for k, v in fields.items():
                        bridge._form[k] = v

    return bridge


# --- per-app registry helpers ---
#
# The bridge registry is held in two places:
#   - `app.state.y_bridges` (a plain dict) is the production owner.
#     The lifespan creates the dict, constructs adapters/detectors
#     there, and tears them down on shutdown.
#   - `_bridges` (module-level) is a fallback for ad-hoc callers
#     (tests, the y-websocket endpoint in Task 7) that don't have an
#     app instance at hand. Production code always passes the dict
#     explicitly so the bridge lifecycle stays scoped to a single
#     FastAPI app instance.

#: Module-level fallback registry. See note above.
_bridges: dict[str, "YBridge"] = {}


def get_or_create_bridge(
    session_id: str,
    *,
    store: _StoreProto,
    bridges: dict[str, "YBridge"] | None = None,
    snapshot_every: int = 25,
    conflict_detector: ConflictDetector | None = None,
    on_conflict: ConflictCallback | None = None,
) -> "YBridge":
    """Get or create the per-session YBridge in the given registry dict.

    Pass the dict that lives on `app.state.y_bridges`. Direct callers
    (tests, the y-websocket endpoint in Task 7) can omit `bridges` —
    it then defaults to the module-level `_bridges` fallback.
    """
    registry = bridges if bridges is not None else _bridges
    bridge = registry.get(session_id)
    if bridge is None:
        bridge = YBridge(
            session_id=session_id,
            store=store,
            snapshot_every=snapshot_every,
            conflict_detector=conflict_detector,
            on_conflict=on_conflict,
        )
        registry[session_id] = bridge
    return bridge


def drop_bridge(session_id: str, *, bridges: dict[str, "YBridge"] | None = None) -> None:
    """Remove a bridge from the given registry. Idempotent.

    Defaults to the module-level `_bridges` fallback when no dict is
    passed; production callers always pass `app.state.y_bridges`.
    """
    registry = bridges if bridges is not None else _bridges
    registry.pop(session_id, None)