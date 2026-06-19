"""Unit tests for the diarization engine module.

These tests cover the new `DiarizationEngine` Protocol, the three
implementations (`NoopDiarization`, `StubDiarization`,
`PyannoteDiarization`), the `pick_dominant_speaker` alignment
algorithm, and the `build_diarization` factory.

The tests are pure-Python — they never import `pyannote.audio` or
`torch`. CI can run them without the `[diarization]` extra installed.
"""

from __future__ import annotations

import sys

import pytest

from src.diarization.engine import (
    DiarizationEngine,
    DiarizedSegment,
    NoopDiarization,
    PyannoteDiarization,
    StubDiarization,
    build_diarization,
    pick_dominant_speaker,
)

# ---------------------------------------------------------------------------
# NoopDiarization
# ---------------------------------------------------------------------------


async def test_noop_diarization_returns_empty_list() -> None:
    """NoopDiarization.diarize() always returns [] regardless of input."""
    noop = NoopDiarization()
    result = await noop.diarize("sess-1", b"\x00" * 100, 16000, start_ms=0, end_ms=10)
    assert result == []


async def test_noop_diarization_reset_is_a_noop() -> None:
    """NoopDiarization.reset() must not raise and have no observable effect."""
    noop = NoopDiarization()
    noop.reset()  # would raise on a bad impl; this should be silent
    # A follow-up diarize() call is still a no-op.
    result = await noop.diarize("sess-1", b"", 16000, start_ms=0, end_ms=0)
    assert result == []


async def test_noop_diarization_conforms_to_protocol() -> None:
    """Structural conformance: a `DiarizationEngine` Protocol duck-type check passes."""
    assert isinstance(NoopDiarization(), DiarizationEngine)


# ---------------------------------------------------------------------------
# pick_dominant_speaker
# ---------------------------------------------------------------------------


def test_pick_dominant_speaker_picks_max_overlap() -> None:
    """The segment with the largest overlap with the query window wins."""
    segs = [
        DiarizedSegment(0, 1000, "A"),
        DiarizedSegment(1000, 2000, "B"),
    ]
    # Query [500, 1500] — A overlaps 500 ms (500-1000), B overlaps 500 ms (1000-1500).
    # Tie-break by earliest start → A wins.
    assert pick_dominant_speaker(segs, 500, 1500) == "A"


def test_pick_dominant_speaker_breaks_ties_by_earliest_start() -> None:
    """On a tie, the segment with the smallest start_ms wins."""
    segs = [
        DiarizedSegment(0, 1000, "A"),
        DiarizedSegment(500, 1500, "B"),
    ]
    # Query [0, 1500] — A overlaps 1000 ms (0-1000), B overlaps 1000 ms (500-1500).
    # Tie → earliest start → A.
    assert pick_dominant_speaker(segs, 0, 1500) == "A"


def test_pick_dominant_speaker_clamps_overlap_to_zero() -> None:
    """A segment fully outside the query window has 0 overlap and is not selected."""
    segs = [DiarizedSegment(5000, 6000, "A")]  # 5-6 s
    # Query [0, 1000] — no overlap with A.
    assert pick_dominant_speaker(segs, 0, 1000) is None


def test_pick_dominant_speaker_empty_list_returns_none() -> None:
    """Empty list → None (orchestrator falls back to chunk.speaker)."""
    assert pick_dominant_speaker([], 0, 1000) is None


def test_pick_dominant_speaker_disjoint_returns_none() -> None:
    """When all segments are disjoint from the query, the dominant label is None."""
    segs = [
        DiarizedSegment(0, 100, "A"),
        DiarizedSegment(200, 300, "B"),
    ]
    # Query [1000, 2000] — disjoint from both.
    assert pick_dominant_speaker(segs, 1000, 2000) is None


def test_pick_dominant_speaker_clear_winner() -> None:
    """When one segment dominates by overlap, it wins even if it starts later."""
    segs = [
        DiarizedSegment(0, 100, "A"),  # overlap 0 with [50, 200] (clamped)
        DiarizedSegment(50, 200, "B"),  # overlap 150 with [50, 200]
    ]
    assert pick_dominant_speaker(segs, 50, 200) == "B"


def test_pick_dominant_speaker_partial_overlap_at_edges() -> None:
    """Edge-touching segments (start==end of query) have 0 overlap."""
    segs = [DiarizedSegment(1000, 2000, "A")]
    # Query ends exactly at segment start → overlap is 0.
    assert pick_dominant_speaker(segs, 0, 1000) is None
    # Query starts exactly at segment end → overlap is 0.
    assert pick_dominant_speaker(segs, 2000, 3000) is None


# ---------------------------------------------------------------------------
# StubDiarization
# ---------------------------------------------------------------------------


async def test_stub_diarization_returns_configured_ranges_offset_by_start_ms() -> None:
    """Configured ranges are in the LOCAL frame; the stub offsets by start_ms."""
    stub = StubDiarization(ranges=[(0, 500, "A"), (500, 1000, "B")])
    result = await stub.diarize("sess-1", b"", 16000, start_ms=1000, end_ms=2000)
    assert result == [
        DiarizedSegment(start_ms=1000, end_ms=1500, label="A"),
        DiarizedSegment(start_ms=1500, end_ms=2000, label="B"),
    ]


async def test_stub_diarization_empty_ranges_returns_empty() -> None:
    """An empty `ranges` argument is equivalent to a noop."""
    stub = StubDiarization()
    result = await stub.diarize("sess-1", b"", 16000, start_ms=0, end_ms=100)
    assert result == []


async def test_stub_diarization_call_count_tracks_invocation() -> None:
    """`call_count` increments by 1 on every `diarize()` call — useful for tests."""
    counter: list[int] = []
    stub = StubDiarization(call_count=counter)
    await stub.diarize("sess-1", b"", 16000, start_ms=0, end_ms=100)
    await stub.diarize("sess-1", b"", 16000, start_ms=100, end_ms=200)
    await stub.diarize("sess-1", b"", 16000, start_ms=200, end_ms=300)
    assert sum(counter) == 3


async def test_stub_diarization_conforms_to_protocol() -> None:
    """Structural conformance: StubDiarization is a DiarizationEngine."""
    assert isinstance(StubDiarization(), DiarizationEngine)


# ---------------------------------------------------------------------------
# build_diarization factory
# ---------------------------------------------------------------------------


def test_build_diarization_dispatches_noop() -> None:
    """`noop` (and aliases `none`, `off`) return a NoopDiarization instance."""
    for name in ("noop", "none", "off", "NOOP"):
        d = build_diarization(name)
        assert isinstance(d, NoopDiarization)


def test_build_diarization_dispatches_pyannote() -> None:
    """`pyannote` (and alias `pyannote-audio`) return a PyannoteDiarization instance.

    Constructing the object does NOT trigger a model download — pyannote
    is lazy-loaded on the first `diarize()` call (see the
    `PyannoteDiarization._ensure_pipeline` test below).
    """
    d = build_diarization("pyannote")
    assert isinstance(d, PyannoteDiarization)
    d2 = build_diarization("pyannote-audio", window_ms=8000)
    assert isinstance(d2, PyannoteDiarization)
    assert d2._window_ms == 8000


def test_build_diarization_rejects_unknown_name() -> None:
    """Unknown backend names raise ValueError with a helpful message."""
    with pytest.raises(ValueError, match="Unknown diarization backend 'bogus'"):
        build_diarization("bogus")


# ---------------------------------------------------------------------------
# PyannoteDiarization (lazy-import verification only)
# ---------------------------------------------------------------------------


def test_pyannote_diarization_constructor_does_not_load_model() -> None:
    """Constructing `PyannoteDiarization` does NOT import pyannote.

    This is critical: importing `src.diarization.engine` (or constructing
    a `PyannoteDiarization`) must never trigger a model download or
    import the heavy `pyannote.audio` package. The model is loaded
    lazily inside `_ensure_pipeline()` on the first `diarize()` call.
    """
    # Snapshot the modules related to pyannote before construction.
    pyannote_modules = {name for name in sys.modules if "pyannote" in name}
    PyannoteDiarization()  # should not import pyannote
    pyannote_modules_after = {name for name in sys.modules if "pyannote" in name}
    assert pyannote_modules_after == pyannote_modules, (
        "PyannoteDiarization() must not import pyannote — found new modules: "
        f"{pyannote_modules_after - pyannote_modules}"
    )


def test_pyannote_diarization_validates_window_ms() -> None:
    """`window_ms` must be a positive integer."""
    with pytest.raises(ValueError, match="window_ms must be positive"):
        PyannoteDiarization(window_ms=0)
    with pytest.raises(ValueError, match="window_ms must be positive"):
        PyannoteDiarization(window_ms=-100)


def test_pyannote_diarization_reset_is_safe_when_unused() -> None:
    """`reset()` on a fresh instance must not raise even though no pipeline was loaded."""
    d = PyannoteDiarization()
    d.reset()  # no pipeline, no windows; should be a safe no-op


# ---------------------------------------------------------------------------
# pick_dominant_speaker additional coverage — used in the orchestrator path
# ---------------------------------------------------------------------------


def test_pick_dominant_speaker_three_way_tie() -> None:
    """A three-way tie resolves to the earliest start_ms."""
    segs = [
        DiarizedSegment(0, 1000, "A"),
        DiarizedSegment(500, 1500, "B"),
        DiarizedSegment(1000, 2000, "C"),
    ]
    # Query [0, 2000] — all overlap 1000 ms. Earliest start = A.
    assert pick_dominant_speaker(segs, 0, 2000) == "A"
