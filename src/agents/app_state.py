"""Server-side AppState — the AG-UI state model.

Mirrors the structure from the genui-agent reference (descriptor-only
snapshot, full state for the snapshot event). The Form + Insight cards
are typed components in `ui.components`.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Surface = Literal["workspace"]


class UIComponent(BaseModel):
    """One typed component in the UI tree.

    `id` is stable across the session. `version` is bumped on every
    mutation; the client uses it to decide whether to apply a snapshot.
    """

    id: str
    surface: Surface = "workspace"
    type: str
    title: str | None = None
    status: str | None = None
    props: dict[str, Any] = Field(default_factory=dict)
    version: int = 0


class UISection(BaseModel):
    components: list[UIComponent] = Field(default_factory=list)


class AppState(BaseModel):
    """Server-side authoritative state. Streamed as STATE_SNAPSHOT events."""

    ui: UISection = Field(default_factory=UISection)
    turn: int = 0


class AppStateSnapshot(BaseModel):
    """Descriptor-only snapshot the client sends in RunAgentInput.state.

    Per the genui-agent lesson: the snapshot stays small (no `props`)
    to bound the request body size. The server responds with a full
    `STATE_SNAPSHOT` event carrying the props.
    """

    components: list[dict[str, Any]] = Field(default_factory=list)
    last_event_offset: str | None = None
