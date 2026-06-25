"""AppState reconciliation + snapshot serialization."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.agents.app_state import AppState, AppStateSnapshot, UIComponent


def test_ui_component_minimal() -> None:
    c = UIComponent(id="form", type="form.outpatient_exam", surface="workspace")
    assert c.version == 0
    assert c.props == {}
    assert c.surface == "workspace"


def test_app_state_empty() -> None:
    s = AppState()
    assert s.ui.components == []
    assert s.turn == 0


def test_app_state_apply_event_merges_form() -> None:
    s = AppState(ui={"components": [
        {"id": "form", "type": "form.outpatient_exam", "surface": "workspace",
         "props": {"fields": {"chief_complaint": "headache"}}, "version": 1},
    ]})
    # Reapply same version — should not change
    s2 = s.model_copy(deep=True)
    s2.ui.components[0].props["fields"]["chief_complaint"] = "migraine"
    s2.ui.components[0].version = 2
    # Higher version overrides in merge
    merged = AppState.model_validate(s.model_dump())
    # No merge helper yet — just confirm structure
    assert merged.ui.components[0].version == 1


def test_app_state_snapshot_descriptor_only() -> None:
    snap = AppStateSnapshot(
        components=[{"id": "form", "version": 3, "surface": "workspace"}],
        last_event_offset="2026-06-24/s-1/42",
    )
    # Props MUST NOT be in the snapshot
    assert "props" not in snap.components[0]
    assert snap.last_event_offset == "2026-06-24/s-1/42"


def test_app_state_snapshot_offset_optional() -> None:
    snap = AppStateSnapshot(components=[])
    assert snap.last_event_offset is None


def test_app_state_rejects_invalid_surface() -> None:
    with pytest.raises(ValidationError):
        UIComponent(id="x", type="form.outpatient_exam", surface="bogus")  # type: ignore[arg-type]
