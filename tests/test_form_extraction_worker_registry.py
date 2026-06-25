"""FormExtractionWorker honors the FormSpec for validation."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from src.agents.form_registry import resolve_legacy_form_spec
from src.agents.schemas import OutpatientExamExtraction
from src.config.scribe import FormExtractionSettings
from src.pubsub import MemoryBroker
from src.workers.form_buffer import ReleaseReason
from src.workers.form_extraction_worker import FormExtractionWorker


class _FakeAgent:
    """Stub agent that bypasses pydantic validation so we can simulate
    an LLM hallucinating an unknown field. Real `OutpatientExamExtraction`
    uses `extra="forbid"`, so direct construction would raise."""

    output_type = OutpatientExamExtraction

    async def run(self, *args: Any, **kwargs: Any) -> Any:
        class _Result:
            def __init__(self, output: Any) -> None:
                self.output = output

        # `model_construct` skips validation — emulates an LLM returning
        # an extra key the schema would normally reject.
        payload = OutpatientExamExtraction.model_construct(
            chief_complaint="headache",
            symptoms="migraine",
            bogus_field="x",
        )
        return _Result(payload)


@pytest.fixture
async def env() -> Any:
    broker = MemoryBroker()
    await broker.start()
    settings = FormExtractionSettings(
        KEYWORDS="",
        INCLUDE_MEMORY_IN_EXTRACTOR=False,
    )
    worker = FormExtractionWorker(
        broker=broker,
        memory=None,
        settings=settings,
        persistent_store=None,
        form_spec=resolve_legacy_form_spec("form.outpatient_exam"),
        build_extractor_agent=lambda: _FakeAgent(),
    )
    yield broker, worker
    await broker.stop()


async def test_worker_filters_unknown_fields(env: Any) -> None:
    broker, worker = env
    sub = broker.subscribe("form_update.s1")
    await sub.__aenter__()

    # Seed the per-session buffer with a segment so the worker has
    # something to release. KEYWORDS is empty so the only way to
    # flush is via FORCE.
    from src.schemas.transcript import TranscriptSegment

    seg = TranscriptSegment(
        session_id="s1",
        speaker="doctor",
        text="headache for three days",
        start_ms=0,
        end_ms=100,
    )
    # `_on_segment` creates the per-session buffer + appends. With
    # KEYWORDS="" and N_TURNS=1 (default is 5 but the worker will
    # only flush on trigger), nothing fires here.
    await worker._on_segment(seg)  # type: ignore[attr-defined]

    # Direct release with FORCE reason — deterministic, bypasses
    # keyword / timeout / N-turns trigger conditions.
    await worker._release("s1", ReleaseReason.FORCE)

    msg = await asyncio.wait_for(sub.get(), timeout=2.0)
    assert "bogus_field" not in msg.fields
    # The valid field is still in the published update.
    assert msg.fields.get("chief_complaint") == "headache"
    assert msg.fields.get("symptoms") == "migraine"
    await sub.__aexit__(None, None, None)