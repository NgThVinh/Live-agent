"""AG-UI protocol event types.

We roll our own Pydantic models for the events we use rather than
pull in a third-party AG-UI client. The wire format is identical:
`event: <TYPE>\ndata: <json>\n\n`.

Reference: https://docs.ag-ui.com (event catalog).
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field


class AGUIEvent(BaseModel):
    """Base for all AG-UI events. Each subclass sets `type` as a class var."""

    type: str


class RunStartedEvent(AGUIEvent):
    type: Literal["RUN_STARTED"] = "RUN_STARTED"
    run_id: str
    thread_id: str | None = None


class RunFinishedEvent(AGUIEvent):
    type: Literal["RUN_FINISHED"] = "RUN_FINISHED"
    run_id: str
    thread_id: str | None = None


class RunErrorEvent(AGUIEvent):
    type: Literal["RUN_ERROR"] = "RUN_ERROR"
    run_id: str | None = None
    message: str


class StateSnapshotEvent(AGUIEvent):
    type: Literal["STATE_SNAPSHOT"] = "STATE_SNAPSHOT"
    snapshot: dict[str, Any]


class CustomEvent(AGUIEvent):
    type: Literal["CUSTOM"] = "CUSTOM"
    name: str
    value: dict[str, Any]


def agui_event_to_sse(event: AGUIEvent) -> str:
    """Serialize an AG-UI event to a Server-Sent Events frame.

    Format per the spec:
        event: <TYPE>\n
        data: <json>\n
        \n
    """
    payload = event.model_dump(mode="json")
    data = json.dumps(payload, separators=(",", ":"))
    return f"event: {event.type}\ndata: {data}\n\n"
