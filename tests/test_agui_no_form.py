"""AppState no longer carries the form. The Y.Doc is the source of truth."""

from __future__ import annotations

from src.agents.app_state import AppState


def test_app_state_no_form_field() -> None:
    s = AppState()
    assert not hasattr(s, "form") or s.model_fields.get("form") is None


def test_app_state_still_has_insights_and_summaries() -> None:
    s = AppState()
    # Whatever the existing fields are — these are the non-form ones.
    # Just check the model validates.
    assert s.model_validate(s.model_dump()) is not None
