"""WorkerManager — boots the global worker fleet."""

from __future__ import annotations

from src.config.scribe import FormExtractionSettings
from src.memory import MemoryStore
from src.persistence import JSONLStore
from src.pubsub import MemoryBroker
from src.workers import WorkerManager


async def test_manager_starts_form_extraction_worker(tmp_path) -> None:
    broker = MemoryBroker()
    await broker.start()
    memory = MemoryStore()
    persistent = JSONLStore(dir=tmp_path, batch_interval_ms=10)
    await persistent.start()
    try:
        mgr = WorkerManager(
            broker=broker,
            memory=memory,
            form_extraction_settings=FormExtractionSettings(_env_file=None),
            persistent_store=persistent,
        )
        await mgr.start()
        try:
            # The new worker is registered and exposes request_force_flush.
            assert hasattr(mgr, "form_extraction")
            assert hasattr(mgr.form_extraction, "request_force_flush")
            # The old workers are gone.
            assert not any(w.name == "gatekeeper" for w in mgr._global_workers)
            assert not any(w.name == "extractor" for w in mgr._global_workers)
        finally:
            await mgr.stop()
    finally:
        await broker.stop()
