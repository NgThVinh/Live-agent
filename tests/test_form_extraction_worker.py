"""FormExtractionWorker — owns the per-session buffer + the form-extractor LLM.

Each transcript segment is appended to a per-session `FormBuffer`. When
the buffer's trigger fires, the worker:
  1. Reads a `MemorySnapshot` from `MemoryStore`.
  2. Calls `build_extractor_agent()`.
  3. Publishes a `FormUpdate` to `form_update.<sid>`.
  4. Persists the released segments + the update via `PersistentStore`.
  5. Clears the buffer.

`request_force_flush(sid)` is the direct method `SessionBridge.aclose()`
calls to force-drain the buffer for that session.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from src.config.scribe import GatekeeperSettings
from src.pubsub import MemoryBroker
from src.schemas.transcript import TranscriptSegment
from src.workers.form_extraction_worker import FormExtractionWorker


def _seg(sid: str, speaker: str, text: str, end_ms: int = 0) -> TranscriptSegment:
    return TranscriptSegment(
        session_id=sid, speaker=speaker, text=text,
        start_ms=0, end_ms=end_ms,
    )


def _settings() -> GatekeeperSettings:
    return GatekeeperSettings(
        MAX_BUFFER_MS=10_000_000,
        KEYWORDS="",
        N_TURNS=3,
        SPEAKER_CHANGE_TRIGGERS=False,
        INCLUDE_MEMORY_IN_EXTRACTOR=False,
    )


async def test_request_force_flush_marks_session_for_release() -> None:
    broker = MemoryBroker()
    await broker.start()
    try:
        worker = FormExtractionWorker(
            broker=broker, memory=None, settings=_settings(), persistent_store=None,
        )
        # The map is empty until force_flush is called.
        assert "s1" not in worker._force_flush  # type: ignore[attr-defined]
        worker.request_force_flush("s1")
        assert "s1" in worker._force_flush  # type: ignore[attr-defined]
    finally:
        await broker.stop()


async def test_force_flush_drains_empty_buffer_without_publishing() -> None:
    """An empty buffer + force flush = no-op. The worker should not
    publish a FormUpdate for a session that has no pending text."""
    broker = MemoryBroker()
    await broker.start()
    try:
        worker = FormExtractionWorker(
            broker=broker, memory=None, settings=_settings(), persistent_store=None,
        )
        worker.request_force_flush("s1")
        # Manually drive the force-flush path (the loop is harder to
        # unit-test; we exercise the same code via `_drain_force_flushes`).
        await worker._drain_force_flushes()  # type: ignore[attr-defined]
        # No publish happened.
        assert broker._subs == []  # type: ignore[attr-defined]
    finally:
        await broker.stop()


async def test_force_flush_publishes_form_update_with_concatenated_text() -> None:
    """Three turns buffered → force flush → one FormUpdate with the
    concatenated text + released segments list."""
    from src.schemas.form_update import FormUpdate
    from src.pubsub import topic_form_update

    broker = MemoryBroker()
    await broker.start()

    captured: list[FormUpdate] = []

    async def _capture(ev: object) -> None:  # type: ignore[no-untyped-def]
        captured.append(ev)  # type: ignore[arg-type]

    sub = broker.subscribe(topic_form_update("s1"))
    await sub.__aenter__()

    # Stub the agent builder so we don't need a real Gemini key.
    from src import agents as _agents_module

    class _StubResult:
        output = type("_O", (), {"non_empty": staticmethod(lambda: {"bp": "120/80"})})()

    class _StubAgent:
        async def run(self, prompt: str, **kwargs: Any) -> _StubResult:  # type: ignore[no-untyped-def]
            return _StubResult()

    def _build() -> _StubAgent:
        return _StubAgent()

    # Patch the symbol the worker imports.
    import src.workers.form_extraction_worker as mod
    original = mod._agents_module.build_extractor_agent  # type: ignore[attr-defined]
    mod._agents_module.build_extractor_agent = _build  # type: ignore[attr-defined]
    try:
        worker = FormExtractionWorker(
            broker=broker, memory=None, settings=_settings(), persistent_store=None,
        )
        # Feed 2 segments into the buffer; force flush.
        await worker._on_segment(_seg("s1", "doctor", "BP 120 over 80", end_ms=100))  # type: ignore[attr-defined]
        await worker._on_segment(_seg("s1", "patient", "today", end_ms=200))  # type: ignore[attr-defined]
        worker.request_force_flush("s1")
        await worker._drain_force_flushes()  # type: ignore[attr-defined]

        # The buffer released 2 segments, agent produced a non-empty
        # FormUpdate, the broker received it on the right topic.
        msg = await asyncio.wait_for(sub.get(), timeout=1.0)
        assert isinstance(msg, FormUpdate)
        assert msg.session_id == "s1"
        assert msg.fields == {"bp": "120/80"}
        assert "BP 120 over 80" in msg.source_text
        assert "today" in msg.source_text
        # Buffer is now empty.
        assert worker._buffers["s1"].is_empty  # type: ignore[attr-defined]
    finally:
        mod._agents_module.build_extractor_agent = original  # type: ignore[attr-defined]
        await sub.__aexit__(None, None, None)
        await broker.stop()


async def test_release_persists_released_segments_and_form_update(tmp_path: Path) -> None:
    """When the persistent store is wired in, a release writes the
    released segments AND the form update to the JSONL."""
    import json
    from datetime import datetime
    from src.persistence.jsonl_store import JSONLStore
    from src.pubsub import topic_form_update

    broker = MemoryBroker()
    await broker.start()
    persistent = JSONLStore(dir=tmp_path, batch_interval_ms=10)
    await persistent.start()

    sub = broker.subscribe(topic_form_update("s1"))
    await sub.__aenter__()

    # Stub the agent builder.
    import src.workers.form_extraction_worker as mod
    class _StubResult:
        output = type("_O", (), {"non_empty": staticmethod(lambda: {"bp": "120/80"})})()
    class _StubAgent:
        async def run(self, prompt: str, **kwargs: Any) -> _StubResult:
            return _StubResult()
    original = mod._agents_module.build_extractor_agent  # type: ignore[attr-defined]
    mod._agents_module.build_extractor_agent = lambda: _StubAgent()  # type: ignore[attr-defined]
    try:
        worker = FormExtractionWorker(
            broker=broker, memory=None, settings=_settings(),
            persistent_store=persistent,
        )
        await worker._on_segment(_seg("s1", "doctor", "BP 120 over 80", end_ms=100))  # type: ignore[attr-defined]
        await worker._on_segment(_seg("s1", "patient", "today", end_ms=200))  # type: ignore[attr-defined]
        worker.request_force_flush("s1")
        await worker._drain_force_flushes()  # type: ignore[attr-defined]
        # Drain the FormUpdate off the broker so the publish completes.
        await asyncio.wait_for(sub.get(), timeout=1.0)

        # Wait for the persistent drain.
        for _ in range(200):
            if persistent._queue.empty() and persistent._last_flush_at is not None:  # type: ignore[attr-defined]
                break
            await asyncio.sleep(0.01)

        date = datetime.utcnow().strftime("%Y-%m-%d")
        path = tmp_path / date / "s1.jsonl"
        assert path.exists()
        kinds = []
        for line in path.read_text().splitlines():
            if line.strip():
                kinds.append(json.loads(line)["kind"])
        # 2 transcripts (the released segments) + 1 form_update.
        assert kinds == ["transcript", "transcript", "form_update"]
    finally:
        mod._agents_module.build_extractor_agent = original  # type: ignore[attr-defined]
        await sub.__aexit__(None, None, None)
        await persistent.stop()
        await broker.stop()


async def test_empty_release_does_not_persist_form_update(tmp_path: Path) -> None:
    """An agent that returns `non_empty() == {}` should not enqueue a
    `form_update` line. The released transcripts are still persisted."""
    import json
    from datetime import datetime
    from src.persistence.jsonl_store import JSONLStore

    broker = MemoryBroker()
    await broker.start()
    persistent = JSONLStore(dir=tmp_path, batch_interval_ms=10)
    await persistent.start()

    import src.workers.form_extraction_worker as mod
    class _StubResult:
        output = type("_O", (), {"non_empty": staticmethod(lambda: {})})()
    class _StubAgent:
        async def run(self, prompt: str, **kwargs: Any) -> _StubResult:
            return _StubResult()
    original = mod._agents_module.build_extractor_agent  # type: ignore[attr-defined]
    mod._agents_module.build_extractor_agent = lambda: _StubAgent()  # type: ignore[arg-type]
    try:
        worker = FormExtractionWorker(
            broker=broker, memory=None, settings=_settings(),
            persistent_store=persistent,
        )
        await worker._on_segment(_seg("s1", "doctor", "hi", end_ms=100))  # type: ignore[attr-defined]
        worker.request_force_flush("s1")
        await worker._drain_force_flushes()  # type: ignore[attr-defined]

        for _ in range(200):
            if persistent._queue.empty() and persistent._last_flush_at is not None:  # type: ignore[attr-defined]
                break
            await asyncio.sleep(0.01)

        date = datetime.utcnow().strftime("%Y-%m-%d")
        path = tmp_path / date / "s1.jsonl"
        assert path.exists()
        kinds = [json.loads(l)["kind"] for l in path.read_text().splitlines() if l.strip()]
        # Just the one transcript. No form_update.
        assert kinds == ["transcript"]
    finally:
        mod._agents_module.build_extractor_agent = original  # type: ignore[attr-defined]
        await persistent.stop()
        await broker.stop()
