"""FormBuffer — per-session gatekeeper logic, no I/O."""

from __future__ import annotations

import time

import pytest

from src.schemas.transcript import TranscriptSegment
from src.workers.form_buffer import FormBuffer, ReleaseReason


def _seg(speaker: str, text: str, end_ms: int = 0) -> TranscriptSegment:
    return TranscriptSegment(
        session_id="s1", speaker=speaker, text=text,
        start_ms=0, end_ms=end_ms,
    )


def test_empty_buffer_does_not_release() -> None:
    buf = FormBuffer(n_turns=3, max_buffer_ms=8000, keywords=[], speaker_change_triggers=True)
    assert buf.is_empty
    assert buf.should_release() is None


def test_n_turns_trigger() -> None:
    buf = FormBuffer(n_turns=3, max_buffer_ms=999_999_999, keywords=[], speaker_change_triggers=False)
    buf.append(_seg("A", "hi"))
    buf.append(_seg("A", "hi"))
    assert buf.should_release() is None
    buf.append(_seg("A", "hi"))
    assert buf.should_release() == ReleaseReason.N_TURNS


def test_speaker_change_trigger_when_enabled() -> None:
    buf = FormBuffer(n_turns=999, max_buffer_ms=999_999_999, keywords=[], speaker_change_triggers=True)
    buf.append(_seg("A", "hello"))
    assert buf.should_release() is None
    buf.append(_seg("B", "world"))
    assert buf.should_release() == ReleaseReason.SPEAKER_CHANGE


def test_speaker_change_ignored_when_disabled() -> None:
    buf = FormBuffer(n_turns=999, max_buffer_ms=999_999_999, keywords=[], speaker_change_triggers=False)
    buf.append(_seg("A", "hello"))
    buf.append(_seg("B", "world"))
    assert buf.should_release() is None


def test_timeout_trigger() -> None:
    buf = FormBuffer(n_turns=999, max_buffer_ms=2000, keywords=[], speaker_change_triggers=False)
    buf.append(_seg("A", "hi"))
    # Pretend 3 seconds have passed.
    assert buf.should_release(now_ms=int(time.time() * 1000) + 3_000) == ReleaseReason.TIMEOUT


def test_keyword_trigger() -> None:
    buf = FormBuffer(n_turns=999, max_buffer_ms=999_999_999, keywords=["chest pain"], speaker_change_triggers=False)
    buf.append(_seg("A", "I have chest pain"))
    assert buf.should_release() == ReleaseReason.KEYWORD


def test_keyword_match_is_case_insensitive() -> None:
    buf = FormBuffer(n_turns=999, max_buffer_ms=999_999_999, keywords=["fever"], speaker_change_triggers=False)
    buf.append(_seg("A", "I have a FEVER"))
    assert buf.should_release() == ReleaseReason.KEYWORD


def test_force_flush_overrides_empty_buffer() -> None:
    buf = FormBuffer(n_turns=999, max_buffer_ms=999_999_999, keywords=[], speaker_change_triggers=False)
    buf.force_flush()
    # Empty buffer + force_flush: should_release returns FORCE so the
    # worker can no-op cleanly. (Worker still calls `release()` to
    # clear, which is a no-op on an empty buffer.)
    assert buf.should_release() == ReleaseReason.FORCE


def test_release_returns_and_clears_segments() -> None:
    buf = FormBuffer(n_turns=3, max_buffer_ms=999_999_999, keywords=[], speaker_change_triggers=False)
    buf.append(_seg("A", "hi"))
    buf.append(_seg("A", "hi"))
    buf.append(_seg("A", "hi"))
    assert buf.should_release() == ReleaseReason.N_TURNS
    released = buf.release()
    assert len(released) == 3
    assert [r.text for r in released] == ["hi", "hi", "hi"]
    assert buf.is_empty
    assert buf.should_release() is None


def test_n_turns_priority_over_keyword_when_both_fire() -> None:
    """N_TURNS is checked first in the spec. Document the order."""
    buf = FormBuffer(n_turns=2, max_buffer_ms=999_999_999, keywords=["pain"], speaker_change_triggers=False)
    buf.append(_seg("A", "I have pain"))  # keyword would fire
    buf.append(_seg("A", "more"))         # n_turns now hits 2
    assert buf.should_release() == ReleaseReason.N_TURNS


def test_age_ms() -> None:
    buf = FormBuffer(n_turns=999, max_buffer_ms=999_999_999, keywords=[], speaker_change_triggers=False)
    assert buf.age_ms() == 0
    buf.append(_seg("A", "hi", end_ms=1000))
    assert buf.age_ms() == 0  # no `now_ms` provided → we use the segment's end_ms as the floor
