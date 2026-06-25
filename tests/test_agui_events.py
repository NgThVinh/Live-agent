"""AG-UI event serialization + SSE frame format."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.agents.agui_events import (
    CustomEvent,
    RunErrorEvent,
    RunFinishedEvent,
    RunStartedEvent,
    StateSnapshotEvent,
    agui_event_to_sse,
)
from src.agents.app_state import AppState


def test_run_started_event() -> None:
    e = RunStartedEvent(run_id="r-1")
    assert e.type == "RUN_STARTED"
    assert e.run_id == "r-1"


def test_run_finished_event() -> None:
    e = RunFinishedEvent(run_id="r-1")
    assert e.type == "RUN_FINISHED"


def test_run_error_event() -> None:
    e = RunErrorEvent(run_id="r-1", message="boom")
    assert e.type == "RUN_ERROR"
    assert e.message == "boom"


def test_state_snapshot_event() -> None:
    e = StateSnapshotEvent(snapshot=AppState().model_dump(mode="json"))
    assert e.type == "STATE_SNAPSHOT"
    assert "ui" in e.snapshot


def test_custom_event_requires_name() -> None:
    with pytest.raises(ValidationError):
        CustomEvent(value={"op": "render"})  # type: ignore[call-arg]


def test_custom_event_genui_render() -> None:
    e = CustomEvent(name="genui", value={"op": "render", "id": "insight-1", "type": "insight_card"})
    assert e.name == "genui"
    assert e.value["op"] == "render"


def test_agui_event_to_sse_run_started() -> None:
    e = RunStartedEvent(run_id="r-1")
    frame = agui_event_to_sse(e)
    assert frame.startswith("event: RUN_STARTED\n")
    assert 'data: {"type":"RUN_STARTED"' in frame
    assert frame.endswith("\n\n")


def test_agui_event_to_sse_state_snapshot() -> None:
    e = StateSnapshotEvent(snapshot={"ui": {"components": []}})
    frame = agui_event_to_sse(e)
    assert "event: STATE_SNAPSHOT\n" in frame
    assert "\\n\\n" not in frame  # JSON-encoded, not raw newlines
    assert frame.endswith("\n\n")


def test_agui_event_to_sse_custom() -> None:
    e = CustomEvent(name="genui", value={"op": "dismiss", "id": "x"})
    frame = agui_event_to_sse(e)
    assert "event: CUSTOM\n" in frame
    assert '"name":"genui"' in frame
