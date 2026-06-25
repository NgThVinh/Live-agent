from __future__ import annotations

from collections.abc import AsyncIterator

from src.persistence.store import PersistentEvent, PersistentStore


def test_persistent_event_transcript_shape() -> None:
    from src.schemas.transcript import TranscriptSegment

    seg = TranscriptSegment(
        session_id="s1",
        speaker="SPEAKER_00",
        text="hello",
        start_ms=0,
        end_ms=500,
    )
    ev = PersistentEvent(
        kind="transcript",
        session_id="s1",
        segment=seg,
    )
    assert ev.kind == "transcript"
    assert ev.session_id == "s1"
    assert ev.segment.text == "hello"


def test_persistent_event_session_close_shape() -> None:
    ev = PersistentEvent(
        kind="session_close",
        session_id="s1",
        transcript_count=42,
        summary_count=3,
        last_end_ms=120000,
    )
    assert ev.kind == "session_close"
    assert ev.transcript_count == 42
    assert ev.summary_count == 3
    assert ev.last_end_ms == 120000


def test_persistent_store_is_a_protocol() -> None:
    # Protocol check: any class implementing the right methods
    # satisfies isinstance() of PersistentStore.
    class _Fake:
        async def start(self) -> None: ...
        async def stop(self) -> None: ...
        def enqueue_transcript(self, seg): ...  # type: ignore[no-untyped-def]
        def enqueue_summary(self, s): ...  # type: ignore[no-untyped-def]
        def enqueue_form_update(self, u): ...  # type: ignore[no-untyped-def]
        def enqueue_user_edit(self, *, sid: str, fields: dict, y_update_b64: str | None = None) -> None: ...  # type: ignore[no-untyped-def]
        def enqueue_y_snapshot(self, *, sid: str, snapshot_b64: str, events_since: int = 0) -> None: ...  # type: ignore[no-untyped-def]
        def enqueue_session_close(self, sid: str, **kw: int) -> None: ...
        def read_session(self, sid: str) -> AsyncIterator[PersistentEvent]: ...
        def read_session_with_offsets(
            self, sid: str
        ) -> AsyncIterator[tuple[str, PersistentEvent]]: ...

    assert isinstance(_Fake(), PersistentStore)
