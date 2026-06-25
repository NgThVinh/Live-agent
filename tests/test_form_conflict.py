"""3-way merge conflict detection: per-field provenance + flag on cross-author edits."""

from __future__ import annotations

from src.forms_runtime.conflict import ConflictDetector


def test_no_conflict_on_first_write() -> None:
    cd = ConflictDetector()
    assert cd.record("chief_complaint", "headache", author="agent") is None


def test_no_conflict_on_same_author_overwrite() -> None:
    cd = ConflictDetector()
    cd.record("chief_complaint", "headache", author="agent")
    assert cd.record("chief_complaint", "headache for 3d", author="agent") is None


def test_conflict_on_user_overwriting_agent() -> None:
    cd = ConflictDetector()
    cd.record("chief_complaint", "headache", author="agent")
    conflict = cd.record("chief_complaint", "headache for 3d", author="user")
    assert conflict is not None
    assert conflict.field == "chief_complaint"
    assert conflict.agent_value == "headache"
    assert conflict.user_value == "headache for 3d"


def test_conflict_on_agent_overwriting_user() -> None:
    cd = ConflictDetector()
    cd.record("chief_complaint", "headache for 3d", author="user")
    conflict = cd.record("chief_complaint", "headache", author="agent")
    assert conflict is not None
    assert conflict.user_value == "headache for 3d"
    assert conflict.agent_value == "headache"


def test_no_conflict_when_user_matches_agent_value() -> None:
    """If the user re-types the same value the agent wrote, no conflict."""
    cd = ConflictDetector()
    cd.record("cc", "headache", author="agent")
    assert cd.record("cc", "headache", author="user") is None


def test_resolution_clears_conflict() -> None:
    cd = ConflictDetector()
    cd.record("cc", "a", author="agent")
    cd.record("cc", "b", author="user")  # conflict
    cd.resolve("cc", chosen_by="user", chosen_value="b")
    # Now the agent overwriting the resolved value is same-author.
    assert cd.record("cc", "c", author="user") is None
    assert cd.has_conflict("cc") is False
