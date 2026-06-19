"""Unit tests for `SpeakerTurnBuffer` — the pure-Python speaker-turn desegmenter.

These tests verify the buffer's contract independently of any broker,
worker, or `SttService`. The buffer is fed `TranscriptSegment`s and
emits `SpeakerTurn`s; nothing else.

The `SpeakerTurn` dataclass has NO `is_complete` / `last_partial_text`
fields — tests assert against the fields that actually exist
(`text`, `start_ms`, `end_ms`, `speaker`, `speaker_role`).

Text-shape note
---------------
The buffer's accumulation uses `TextStitcher.merge(prior, new)`, which
detects word-prefix overlap by splitting on whitespace and matching
whole words. Punctuation stays attached to its word, so
`TextStitcher.merge("hello", "hello.")` does NOT detect overlap (the
word is `"hello."` not `"hello"`). The tests below use partial/final
text pairs whose words line up cleanly.
"""

from __future__ import annotations

from src.schemas.transcript import SpeakerRole, TranscriptSegment
from src.transcription.speaker_turn_buffer import SpeakerTurn, SpeakerTurnBuffer


# --------------------------------------------------------------------- #
# Helpers                                                               #
# --------------------------------------------------------------------- #


def _seg(
    *,
    session_id: str = "s1",
    speaker: str = "spk",
    speaker_role: SpeakerRole = SpeakerRole.OTHER,
    kind: str | None = "partial",
    text: str = "",
    start_ms: int = 0,
    end_ms: int = 0,
) -> TranscriptSegment:
    return TranscriptSegment(
        session_id=session_id,
        speaker=speaker,
        speaker_role=speaker_role,
        kind=kind,
        text=text,
        start_ms=start_ms,
        end_ms=end_ms,
    )


# --------------------------------------------------------------------- #
# Tests                                                                 #
# --------------------------------------------------------------------- #


def test_buffer_partial_returns_none_no_emit() -> None:
    """Feeding a `kind="partial"` segment returns `None` — the buffer
    is buffering, not emitting. No `SpeakerTurn` is produced."""
    buf = SpeakerTurnBuffer()
    result = buf.feed(
        _seg(kind="partial", text="hello", start_ms=0, end_ms=100)
    )
    assert result is None


def test_buffer_accumulates_partials_per_speaker() -> None:
    """Three partials for the same `(session, speaker)` accumulate
    into one merged text inside the buffer's internal state. The
    merge is via `TextStitcher.merge()` so word-overlap is deduped
    and non-overlapping text is concatenated."""
    buf = SpeakerTurnBuffer()
    # Use the same emission shape that Deepgram / BatchSttService
    # produce: each partial carries the cumulative text up to this
    # chunk (so partial 2 has word-prefix overlap with partial 1).
    buf.feed(_seg(kind="partial", text="this transcript is", start_ms=0, end_ms=100))
    buf.feed(_seg(kind="partial", text="this transcript is complete", start_ms=100, end_ms=200))
    # Drive a final to flush the buffer so we can inspect the result.
    turn = buf.feed(_seg(kind="final", text="this transcript is complete", start_ms=0, end_ms=200))
    assert turn is not None
    # TextStitcher.merge() detects word-prefix overlap and keeps the
    # longer hypothesis; final merge with the same text is idempotent.
    assert turn.text == "this transcript is complete"


def test_buffer_final_flushes_one_speaker_turn() -> None:
    """3 partials + 1 final for `speaker00` produce exactly one
    `SpeakerTurn` with the stitched text. The returned turn has no
    `is_complete` attribute."""
    buf = SpeakerTurnBuffer()
    buf.feed(_seg(speaker="speaker00", kind="partial", text="hello", start_ms=0, end_ms=100))
    buf.feed(_seg(speaker="speaker00", kind="partial", text="hello there", start_ms=100, end_ms=200))
    buf.feed(_seg(speaker="speaker00", kind="partial", text="hello there friend", start_ms=200, end_ms=300))
    turn = buf.feed(_seg(speaker="speaker00", kind="final", text="hello there friend", start_ms=0, end_ms=400))
    assert turn is not None
    assert isinstance(turn, SpeakerTurn)
    assert turn.text == "hello there friend"
    # No `is_complete` / `last_partial_text` field on the turn.
    assert not hasattr(turn, "is_complete")
    assert not hasattr(turn, "last_partial_text")


def test_buffer_two_speakers_interleaved_flushes_independently() -> None:
    """Interleaved partials across two speakers flush independently:
    each speaker's `kind="final"` produces exactly one turn with the
    right speaker label; the other speaker's pending partials are
    unaffected."""
    buf = SpeakerTurnBuffer()
    # speaker00 partials
    buf.feed(_seg(speaker="speaker00", kind="partial", text="hello", start_ms=0, end_ms=100))
    buf.feed(_seg(speaker="speaker01", kind="partial", text="hi", start_ms=100, end_ms=200))
    buf.feed(_seg(speaker="speaker00", kind="partial", text="hello there", start_ms=200, end_ms=300))
    buf.feed(_seg(speaker="speaker01", kind="partial", text="hi back", start_ms=300, end_ms=400))
    # speaker00 finishes — its own turn flushes
    turn_a = buf.feed(_seg(speaker="speaker00", kind="final", text="hello there", start_ms=0, end_ms=400))
    assert turn_a is not None
    assert turn_a.speaker == "speaker00"
    assert turn_a.text == "hello there"
    # speaker01 still buffered (its final hasn't arrived)
    # speaker01 finishes — its own turn flushes
    turn_b = buf.feed(_seg(speaker="speaker01", kind="final", text="hi back", start_ms=100, end_ms=500))
    assert turn_b is not None
    assert turn_b.speaker == "speaker01"
    assert turn_b.text == "hi back"


def test_buffer_final_with_no_prior_partials() -> None:
    """Feeding only a `kind="final"` (no prior partials) produces one
    `SpeakerTurn` with just `final.text`. No crash, no empty pending."""
    buf = SpeakerTurnBuffer()
    turn = buf.feed(_seg(kind="final", text="single shot utterance", start_ms=0, end_ms=500))
    assert turn is not None
    assert turn.text == "single shot utterance"
    assert turn.start_ms == 0
    assert turn.end_ms == 500


def test_buffer_handles_both_delta_and_full_hypothesis_emission() -> None:
    """Key contract test: both backend emission shapes (delta and
    full hypothesis) produce the same final `SpeakerTurn.text`.

    * **Full-hypothesis shape** (Deepgram / `BatchSttService` /
      `GeminiSttService` pre-aggregated): each partial carries the
      cumulative text up to that chunk.
    * **Delta shape** (Zipformer / raw Gemini Live API): each partial
      carries only the new text since the previous segment.
    """
    # Full-hypothesis shape
    buf1 = SpeakerTurnBuffer()
    buf1.feed(_seg(kind="partial", text="this transcript is", start_ms=0, end_ms=100))
    buf1.feed(_seg(kind="partial", text="this transcript is complete", start_ms=100, end_ms=200))
    full_turn = buf1.feed(_seg(kind="final", text="this transcript is complete", start_ms=0, end_ms=200))
    assert full_turn is not None
    assert full_turn.text == "this transcript is complete"

    # Delta shape
    buf2 = SpeakerTurnBuffer()
    buf2.feed(_seg(kind="partial", text="this transcript is", start_ms=0, end_ms=100))
    buf2.feed(_seg(kind="partial", text="complete", start_ms=100, end_ms=200))
    delta_turn = buf2.feed(_seg(kind="final", text="this transcript is complete", start_ms=0, end_ms=200))
    assert delta_turn is not None
    assert delta_turn.text == "this transcript is complete"

    # Both shapes produce the same final text — the broker contract
    # is uniform regardless of which emission shape the backend uses.
    assert full_turn.text == delta_turn.text


def test_buffer_partials_out_of_order_dont_break() -> None:
    """Out-of-order finals don't disturb the other speaker's buffer.

    Drives: speaker00 partial → speaker01 final (must NOT flush
    speaker00) → speaker00 final (flushes speaker00 cleanly).
    """
    buf = SpeakerTurnBuffer()
    buf.feed(_seg(speaker="speaker00", kind="partial", text="hello", start_ms=0, end_ms=100))
    # speaker01 final arrives first; speaker01 has no prior partials
    # so this just emits a single-shot turn for speaker01.
    turn_s1 = buf.feed(_seg(speaker="speaker01", kind="final", text="hi", start_ms=100, end_ms=200))
    assert turn_s1 is not None
    assert turn_s1.speaker == "speaker01"
    # speaker00 final arrives; speaker00's accumulated partial should
    # flush with the correct text.
    turn_s0 = buf.feed(_seg(speaker="speaker00", kind="final", text="hello", start_ms=0, end_ms=200))
    assert turn_s0 is not None
    assert turn_s0.speaker == "speaker00"
    assert turn_s0.text == "hello"


def test_buffer_flush_session_emits_pending_turns() -> None:
    """`flush_session()` returns a `SpeakerTurn` for every pending
    speaker at session-end. The returned turns have NO `is_complete`
    field — downstream consumers treat them uniformly."""
    buf = SpeakerTurnBuffer()
    buf.feed(_seg(speaker="speaker00", kind="partial", text="hello", start_ms=0, end_ms=100))
    buf.feed(_seg(speaker="speaker01", kind="partial", text="world", start_ms=100, end_ms=200))
    turns = buf.flush_session("s1")
    assert len(turns) == 2
    by_speaker = {t.speaker: t for t in turns}
    assert by_speaker["speaker00"].text == "hello"
    assert by_speaker["speaker01"].text == "world"
    for t in turns:
        assert not hasattr(t, "is_complete")


def test_buffer_flush_session_clears_state() -> None:
    """After `flush_session()`, the buffer's internal state for that
    session is empty — re-flushing returns nothing."""
    buf = SpeakerTurnBuffer()
    buf.feed(_seg(speaker="speaker00", kind="partial", text="hello", start_ms=0, end_ms=100))
    first = buf.flush_session("s1")
    assert len(first) == 1
    second = buf.flush_session("s1")
    assert second == []


def test_buffer_flush_session_does_not_affect_other_sessions() -> None:
    """`flush_session(s1)` only clears s1's pending partials; s2's
    pending partials are untouched and emit on their own flush."""
    buf = SpeakerTurnBuffer()
    buf.feed(_seg(session_id="s1", speaker="speaker00", kind="partial", text="hello", start_ms=0, end_ms=100))
    buf.feed(_seg(session_id="s2", speaker="speaker00", kind="partial", text="world", start_ms=0, end_ms=100))
    turns_s1 = buf.flush_session("s1")
    assert len(turns_s1) == 1
    assert turns_s1[0].text == "hello"
    assert turns_s1[0].session_id == "s1"
    # s2 still buffered
    turns_s2 = buf.flush_session("s2")
    assert len(turns_s2) == 1
    assert turns_s2[0].text == "world"
    assert turns_s2[0].session_id == "s2"


def test_buffer_speaker_role_propagates_from_final() -> None:
    """The buffer emits the FINAL segment's `SpeakerRole` on the
    `SpeakerTurn`. The final is the most authoritative point in the
    turn — the `RoleMapper` re-runs on every yielded segment, so the
    final may reflect a mid-turn role change. The buffer treats the
    final's role as authoritative."""
    buf = SpeakerTurnBuffer()
    # First partial: PRACTITIONER
    buf.feed(
        _seg(speaker="spk", kind="partial", text="hello", speaker_role=SpeakerRole.PRACTITIONER)
    )
    # Second partial: still PRACTITIONER
    buf.feed(
        _seg(speaker="spk", kind="partial", text="hello there", speaker_role=SpeakerRole.PRACTITIONER)
    )
    # Final: role has now shifted to PATIENT (e.g., a role re-mapping
    # happened mid-turn). The buffer emits the final's role.
    turn = buf.feed(
        _seg(speaker="spk", kind="final", text="hello there", speaker_role=SpeakerRole.PATIENT)
    )
    assert turn is not None
    assert turn.speaker_role == SpeakerRole.PATIENT


def test_buffer_start_end_ms_use_turn_bounds() -> None:
    """The emitted `SpeakerTurn.start_ms` is the earliest start_ms
    across all partials; `end_ms` is the final's end_ms. This gives
    downstream consumers the full turn window for time-based indexing."""
    buf = SpeakerTurnBuffer()
    buf.feed(_seg(kind="partial", text="hello", start_ms=100, end_ms=200))
    buf.feed(_seg(kind="partial", text="hello there", start_ms=200, end_ms=400))
    turn = buf.feed(_seg(kind="final", text="hello there", start_ms=400, end_ms=500))
    assert turn is not None
    assert turn.start_ms == 100, "start_ms is the earliest partial start"
    assert turn.end_ms == 500, "end_ms is the final's end_ms"
