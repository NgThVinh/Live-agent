"""AGUIEventBus: bridges pubsub FormUpdate/CopilotInsight → AG-UI events."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from src.agents.agui_event_bus import AGUIEventBus, AGUISubscription
from src.agents.agui_events import (
    CustomEvent,
    RunFinishedEvent,
    RunStartedEvent,
    StateSnapshotEvent,
)
from src.agents.form_registry import resolve_legacy_form_spec
from src.persistence.jsonl_store import JSONLStore
from src.pubsub import MemoryBroker
from src.schemas.form_update import FormUpdate
from src.schemas.insights import (
    CopilotInsight,
    InsightSource,
    InsightType,
    InsightUrgency,
)


@pytest.fixture
async def broker() -> MemoryBroker:
    b = MemoryBroker()
    await b.start()
    return b


@pytest.fixture
def store(tmp_path: Path):
    s = JSONLStore(dir=tmp_path / "data")
    return s


@pytest.fixture
def form_spec():
    return resolve_legacy_form_spec("form.outpatient_exam")


@pytest.fixture
async def bus(broker, store, form_spec):
    b = AGUIEventBus(
        session_id="s1",
        broker=broker,
        persistent_store=store,
        form_spec=form_spec,
    )
    await b.start()
    yield b
    await b.stop()


async def test_bus_initial_state_is_empty(bus: AGUIEventBus) -> None:
    assert bus.state.ui.components == []
    assert bus.last_event_offset is None


async def test_form_update_no_longer_emits_run_cycle(bus: AGUIEventBus, broker: MemoryBroker) -> None:
    """Form writes now go through YBridge, not the AG-UI bus.

    The bus keeps the form_update subscription alive so the broker
    doesn't backpressure, but emits no AG-UI events for it.
    """
    sub = bus.subscribe()
    await sub.ready.wait()

    await broker.publish("form_update.s1", FormUpdate(session_id="s1", fields={"chief_complaint": "headache"}))

    # Nothing should arrive on the AG-UI bus for a form update.
    async with sub:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(sub.get(), timeout=0.2)


async def test_insight_emits_custom_then_snapshot(bus: AGUIEventBus, broker: MemoryBroker) -> None:
    sub = bus.subscribe()
    await sub.ready.wait()

    insight = CopilotInsight(
        session_id="s1",
        type=InsightType.SENTIMENT_ALERT,
        urgency=InsightUrgency.HIGH,
        title="Possible MI",
        body="chest pain with risk factors",
        source=InsightSource(session_id="s1", speaker="SPEAKER_00", start_ms=0, end_ms=1000),
    )
    await broker.publish("insight.s1", insight)

    events = []
    async with sub:
        for _ in range(4):
            events.append(await asyncio.wait_for(sub.get(), timeout=2.0))

    types = [e.type for e in events]
    assert types == ["RUN_STARTED", "CUSTOM", "STATE_SNAPSHOT", "RUN_FINISHED"]

    custom = next(e for e in events if isinstance(e, CustomEvent))
    assert custom.name == "genui"
    assert custom.value["op"] == "render"
    assert custom.value["type"] == "insight_card"

    snap = next(e for e in events if isinstance(e, StateSnapshotEvent))
    insight_comp = next(
        c for c in snap.snapshot["ui"]["components"] if c["type"] == "insight_card"
    )
    assert insight_comp["props"]["urgency"] == "high"
    assert insight_comp["props"]["title"] == "Possible MI"


async def test_subscribers_each_get_their_own_copy(bus: AGUIEventBus, broker: MemoryBroker) -> None:
    """Verify insight fan-out still works — form updates no longer go through the bus."""
    sub_a = bus.subscribe()
    sub_b = bus.subscribe()
    await sub_a.ready.wait()
    await sub_b.ready.wait()

    insight = CopilotInsight(
        session_id="s1",
        type=InsightType.SENTIMENT_ALERT,
        urgency=InsightUrgency.HIGH,
        title="cross-check",
        body="both subs",
        source=InsightSource(session_id="s1", speaker="SPEAKER_00", start_ms=0, end_ms=1000),
    )
    await broker.publish("insight.s1", insight)

    # Both subs see the cycle.
    for sub in (sub_a, sub_b):
        async with sub:
            types = []
            for _ in range(4):
                e = await asyncio.wait_for(sub.get(), timeout=2.0)
                types.append(e.type)
            assert types == ["RUN_STARTED", "CUSTOM", "STATE_SNAPSHOT", "RUN_FINISHED"]


async def test_replay_from_offset(bus: AGUIEventBus, broker: MemoryBroker, store: JSONLStore) -> None:
    # Persist the FormUpdate directly (the bus doesn't write to JSONL;
    # that's the FormExtractionWorker's job in production).
    update = FormUpdate(session_id="s1", fields={"chief_complaint": "headache"})
    store.enqueue_form_update(update)
    await store._flush_once()  # type: ignore[attr-defined]

    # Reconstruct state from JSONL into the bus. Form updates are
    # ignored by the bus now; only the offset cursor advances.
    await bus._reconstruct_from_jsonl()  # type: ignore[attr-defined]

    # Now ask the bus to replay from the start.
    events = [e async for e in bus.replay_from_offset(after=None)]
    # The bus emits a single STATE_SNAPSHOT from the insight path.
    assert any(e.type == "STATE_SNAPSHOT" for e in events)


async def test_form_conflict_event_emitted(bus: AGUIEventBus) -> None:
    """`on_form_conflict` is the new way to surface a divergent write.
    It emits a CUSTOM AG-UI event named 'form_conflict'."""
    from src.agents.agui_events import FormConflictEvent

    sub = bus.subscribe()
    await sub.ready.wait()

    bus.on_form_conflict(FormConflictEvent(
        field="chief_complaint",
        value_user="headache for 3 days",
        value_agent="headache",
        ts_user=1.0,
        ts_agent=2.0,
    ))

    events = []
    async with sub:
        for _ in range(4):
            events.append(await asyncio.wait_for(sub.get(), timeout=2.0))

    types = [e.type for e in events]
    assert types == ["RUN_STARTED", "CUSTOM", "STATE_SNAPSHOT", "RUN_FINISHED"]
    custom = next(e for e in events if isinstance(e, CustomEvent))
    assert custom.name == "form_conflict"
    assert custom.value["field"] == "chief_complaint"
    assert custom.value["value_user"] == "headache for 3 days"
    assert custom.value["value_agent"] == "headache"
