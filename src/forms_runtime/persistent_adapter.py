"""Adapter that lets `YBridge` talk to any `JSONLStore`-like object.

The bridge is wired against a small Protocol with kwargs-shaped
enqueue methods (`enqueue_form_update`, `enqueue_user_edit`,
`enqueue_y_snapshot`). The real `PersistentStore` API takes a
`FormUpdate` model instance for the agent-write path. This adapter
hides that mismatch so the bridge stays storage-agnostic and can be
constructed in tests or in non-lifespan contexts (e.g. the upcoming
y-websocket endpoint in Task 7) against any object that quacks like
`PersistentStore`.

Lifespan-friendly: takes the store at construction time and exposes
no async lifecycle. Drop it on the floor when the app shuts down; the
real store is owned by the lifespan.
"""

from __future__ import annotations

from typing import Protocol


class JSONLStoreLike(Protocol):
    """Structural type for the subset of `PersistentStore` we use."""

    def enqueue_form_update(self, update: object) -> None: ...
    def enqueue_user_edit(self, *, session_id: str, fields: dict, y_update_b64: str | None = None) -> None: ...
    def enqueue_y_snapshot(self, *, session_id: str, snapshot_b64: str, events_since: int) -> None: ...


class PersistentStoreAdapter:
    """Adapts a `JSONLStoreLike` to the kwargs-style protocol `YBridge`
    expects.

    Why kwargs on one side and a model on the other? `YBridge` was
    written without a hard import on `FormUpdate` so it stays trivial
    to test (a stub store can satisfy the protocol in two lines). The
    real store accepts a `FormUpdate` because that shape is also what
    the pubsub serializes — having two callers (broker + bridge)
    agree on the same schema avoids drift.
    """

    def __init__(self, store: JSONLStoreLike) -> None:
        self._store = store

    def enqueue_form_update(
        self,
        *,
        session_id: str,
        fields: dict,
        source_text: str,
        y_update_b64: str | None = None,
    ) -> None:
        # Local import: keeps `forms_runtime` free of a hard dependency
        # on `schemas` so the runtime module stays cheap to import.
        from src.schemas.form_update import FormUpdate

        update = FormUpdate(
            session_id=session_id,
            fields=fields,
            source_text=source_text,
            y_update_b64=y_update_b64,
        )
        self._store.enqueue_form_update(update)

    def enqueue_user_edit(
        self,
        *,
        session_id: str,
        fields: dict,
        y_update_b64: str | None = None,
    ) -> None:
        self._store.enqueue_user_edit(
            session_id=session_id,
            fields=fields,
            y_update_b64=y_update_b64,
        )

    def enqueue_y_snapshot(
        self,
        *,
        session_id: str,
        snapshot_b64: str,
        events_since: int,
    ) -> None:
        self._store.enqueue_y_snapshot(
            session_id=session_id,
            snapshot_b64=snapshot_b64,
            events_since=events_since,
        )
