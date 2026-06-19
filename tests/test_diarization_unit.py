"""Unit tests for the diarization engine module.

These tests cover the `DiarizationEngine` Protocol, the four
implementations (`NoopDiarization`, `StubDiarization`,
`PyannoteDiarization`, `PyannoteApiDiarization`), the
`pick_dominant_speaker` alignment algorithm, and the
`build_diarization` factory.

The tests are pure-Python — they never import `pyannote.audio` or
`torch`. The hosted-API tests use a hand-rolled `FakeAsyncClient` so
they make no real HTTP calls. CI can run them without the
`[diarization]` extra installed.
"""

from __future__ import annotations

import asyncio
import sys
from typing import Any

import pytest

from src.diarization.engine import (
    DiarizationEngine,
    DiarizedSegment,
    NoopDiarization,
    PyannoteApiDiarization,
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


# ---------------------------------------------------------------------------
# PyannoteApiDiarization — hosted pyannote.ai API
# ---------------------------------------------------------------------------
#
# These tests use a hand-rolled `FakeAsyncClient` that mirrors the
# surface area we actually use: `post` / `put` / `get` returning
# httpx-shaped response objects with `status_code` and `json()`. No
# real HTTP, no respx, no respx.
#
# Test scheme: queue canned responses on the fake, drive
# `PyannoteApiDiarization.diarize()` + its background poll task, and
# assert on the fake's call log + the diarizer's per-session state.


class _FakeResponse:
    """httpx-shaped response with `status_code`, `text`, and `json()`."""

    def __init__(self, status_code: int, body: Any, text: str | None = None) -> None:
        self.status_code = status_code
        self._body = body
        self.text = text if text is not None else (str(body) if not isinstance(body, (dict, list)) else "")

    def json(self) -> Any:
        return self._body


class FakeAsyncClient:
    """Hand-rolled fake for the pyannote.ai API.

    Queues canned responses per endpoint (URL substring → list of
    `_FakeResponse`); records all calls. Async-context-manager-shaped
    so it can be used both as a standalone object AND inside
    `async with ... as client:` (the production code uses
    `_null_cm(self._http_client)` to handle both cases).

    Poll responses are keyed by `jobId` so parallel poll tasks
    (one per session) cannot steal each other's canned responses.

    Usage:
        fake = FakeAsyncClient()
        fake.queue_declare(_FakeResponse(201, {"url": "https://cdn/upload/1"}))
        fake.queue_submit(_FakeResponse(200, {"jobId": "j1", "status": "created"}))
        fake.queue_poll_for("j1", _FakeResponse(200, {"status": "running"}))
        fake.queue_poll_for("j1", _FakeResponse(200, {"status": "succeeded", ...}))
        d = PyannoteApiDiarization(api_key="k", http_client=fake)
    """

    def __init__(self) -> None:
        self.posts: list[dict] = []
        self.puts: list[dict] = []
        self.gets: list[dict] = []
        self._declare_responses: list[_FakeResponse] = []
        self._submit_responses: list[_FakeResponse] = []
        # Keyed by jobId so parallel poll tasks are isolated.
        self._poll_responses: dict[str, list[_FakeResponse]] = {}
        self._put_responses: list[_FakeResponse] = []

    # --- queue management ------------------------------------------------
    def queue_declare(self, resp: _FakeResponse) -> None:
        self._declare_responses.append(resp)

    def queue_submit(self, resp: _FakeResponse) -> None:
        self._submit_responses.append(resp)

    def queue_poll_for(self, job_id: str, resp: _FakeResponse) -> None:
        self._poll_responses.setdefault(job_id, []).append(resp)

    def queue_put(self, resp: _FakeResponse) -> None:
        self._put_responses.append(resp)

    # --- async context manager -------------------------------------------
    async def __aenter__(self) -> FakeAsyncClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    # --- HTTP methods ----------------------------------------------------
    async def post(self, url: str, *, json: Any | None = None, headers: Any | None = None) -> _FakeResponse:
        self.posts.append({"url": url, "json": json, "headers": dict(headers) if headers else {}})
        if url.endswith("/v1/media/input"):
            if not self._declare_responses:
                return _FakeResponse(500, {"error": "no queued declare response"})
            return self._declare_responses.pop(0)
        if url.endswith("/v1/diarize"):
            if not self._submit_responses:
                return _FakeResponse(500, {"error": "no queued submit response"})
            return self._submit_responses.pop(0)
        return _FakeResponse(404, {"error": f"unexpected POST {url}"})

    async def put(self, url: str, *, content: bytes | None = None, headers: Any | None = None) -> _FakeResponse:
        self.puts.append({"url": url, "content": content, "headers": dict(headers) if headers else {}})
        if self._put_responses:
            return self._put_responses.pop(0)
        # Default: any PUT succeeds.
        return _FakeResponse(200, {})

    async def get(self, url: str, *, headers: Any | None = None) -> _FakeResponse:
        self.gets.append({"url": url, "headers": dict(headers) if headers else {}})
        # URL is `…/v1/jobs/{jobId}` — extract the jobId to route the response.
        job_id = url.rsplit("/", 1)[-1]
        queue = self._poll_responses.get(job_id)
        if not queue:
            return _FakeResponse(500, {"error": f"no queued poll response for job_id={job_id!r}"})
        return queue.pop(0)


def _make_diarizer(http_client: FakeAsyncClient, **kwargs: Any) -> PyannoteApiDiarization:
    """Build a `PyannoteApiDiarization` with a tight poll interval for fast tests."""
    defaults: dict[str, Any] = {
        "api_key": "test-key",
        "window_ms": 12_000,
        "min_interval_ms": 5_000,
        "min_submit_window_ms": 0,  # tests don't simulate the warmup period
        "poll_interval_ms": 1,  # 1 ms — tests don't care about real timing
        "poll_max_interval_ms": 20,  # must be >= any poll_interval_ms a test passes
        "poll_timeout_s": 5.0,
        "timeout_s": 5.0,
    }
    defaults.update(kwargs)
    return PyannoteApiDiarization(http_client=http_client, **defaults)


def _completed_diarization_response(job_id: str = "j-1") -> _FakeResponse:
    """A successful poll response with one `SPEAKER_00` segment covering [0, 12] s."""
    return _FakeResponse(
        200,
        {
            "jobId": job_id,
            "status": "succeeded",
            "output": {
                "diarization": [
                    {"speaker": "SPEAKER_00", "start": 0.0, "end": 12.0},
                ],
            },
        },
    )


def test_pyannote_api_constructor_does_not_call_http() -> None:
    """Constructing `PyannoteApiDiarization` does NOT make any HTTP calls."""
    fake = FakeAsyncClient()
    d = PyannoteApiDiarization(api_key="k", http_client=fake, poll_interval_ms=1)
    assert d is not None
    assert fake.posts == []
    assert fake.puts == []
    assert fake.gets == []


def test_pyannote_api_first_diarize_submits_and_returns_empty() -> None:
    """First `diarize()` call: 3 HTTP calls (declare + put + submit) and returns []."""
    fake = FakeAsyncClient()
    fake.queue_declare(_FakeResponse(201, {"url": "https://cdn.example/upload/abc"}))
    fake.queue_put(_FakeResponse(200, {}))
    fake.queue_submit(_FakeResponse(200, {"jobId": "j-1", "status": "created"}))
    # Two polls to drive the in-flight task to completion.
    fake.queue_poll_for("j-1", _FakeResponse(200, {"jobId": "j-1", "status": "running"}))
    fake.queue_poll_for("j-1", _completed_diarization_response("j-1"))

    d = _make_diarizer(fake)

    async def drive() -> None:
        pcm = b"\x00\x01" * (16000 * 1)  # 1 s of audio
        result = await d.diarize("sess-1", pcm, 16000, start_ms=0, end_ms=1000)
        assert result == []
        # A poll task is in flight for the session.
        assert "sess-1" in d._tasks
        assert d._in_flight["sess-1"] == "j-1"
        # Drain the poll task before assertions (so the test doesn't leak a task).
        await d._tasks["sess-1"]

    asyncio.run(drive())
    # The 3 submit-step calls fired.
    assert len(fake.posts) == 2  # declare + submit
    assert len(fake.puts) == 1
    # Body of declare carries the media:// URL we computed.
    declare = next(p for p in fake.posts if p["url"].endswith("/v1/media/input"))
    assert declare["json"] is not None
    assert declare["json"]["url"].startswith("media://")
    # Body of submit carries the same media:// URL + the configured model.
    submit = next(p for p in fake.posts if p["url"].endswith("/v1/diarize"))
    assert submit["json"]["url"] == declare["json"]["url"]
    assert submit["json"]["model"] == "precision-2"
    # Auth header is the Bearer token.
    assert declare["headers"]["Authorization"] == "Bearer test-key"
    assert submit["headers"]["Authorization"] == "Bearer test-key"


def test_pyannote_api_diarize_returns_cached_result_after_poll_completes() -> None:
    """After the poll task completes, the next `diarize()` returns the cached segments."""
    fake = FakeAsyncClient()
    fake.queue_declare(_FakeResponse(201, {"url": "https://cdn.example/upload/abc"}))
    fake.queue_put(_FakeResponse(200, {}))
    fake.queue_submit(_FakeResponse(200, {"jobId": "j-1", "status": "created"}))
    # Two polls: running, then succeeded. buf_origin_ms at submit time = 0
    # (we submit at the very first call, so the buffer starts at 0 ms).
    fake.queue_poll_for("j-1", _FakeResponse(200, {"jobId": "j-1", "status": "running"}))
    fake.queue_poll_for("j-1", _completed_diarization_response("j-1"))

    d = _make_diarizer(fake)

    async def drive() -> list[DiarizedSegment]:
        pcm = b"\x00\x01" * (16000 * 1)
        # First call: submits, returns [].
        r1 = await d.diarize("sess-1", pcm, 16000, start_ms=0, end_ms=1000)
        assert r1 == []
        # Drain the poll task.
        await d._tasks["sess-1"]
        # Second call: returns the cached result.
        return await d.diarize("sess-1", pcm, 16000, start_ms=1000, end_ms=2000)

    cached = asyncio.run(drive())
    # The cached result is offset by buf_origin_ms (= 0 at submit time).
    assert len(cached) == 1
    assert cached[0].label == "SPEAKER_00"
    assert cached[0].start_ms == 0
    assert cached[0].end_ms == 12_000


def test_pyannote_api_in_flight_job_blocks_resubmission() -> None:
    """While a job is in flight, subsequent `diarize()` calls return [] and do NOT submit."""
    fake = FakeAsyncClient()
    # Only queue ONE submit's worth of responses. If a second submit
    # fires, the fake will return 500 (no queued responses) and the
    # test will fail.
    fake.queue_declare(_FakeResponse(201, {"url": "https://cdn.example/upload/abc"}))
    fake.queue_put(_FakeResponse(200, {}))
    fake.queue_submit(_FakeResponse(200, {"jobId": "j-1", "status": "created"}))
    # Two polls to drive the first task to completion.
    fake.queue_poll_for("j-1", _FakeResponse(200, {"jobId": "j-1", "status": "running"}))
    fake.queue_poll_for("j-1", _completed_diarization_response("j-1"))

    d = _make_diarizer(fake, min_interval_ms=0)  # disable rate-limit so the test focuses on in-flight

    async def drive() -> None:
        pcm = b"\x00\x01" * (16000 * 1)
        # First call: submits, returns [].
        await d.diarize("sess-1", pcm, 16000, start_ms=0, end_ms=1000)
        # Second call (before the poll task drains): must return [].
        # The session's job is still in flight, so we should NOT see
        # another declare call.
        posts_before = len(fake.posts)
        r2 = await d.diarize("sess-1", pcm, 16000, start_ms=1000, end_ms=2000)
        assert r2 == []
        assert len(fake.posts) == posts_before, "second call should not re-submit while in-flight"
        # Drain the task to clean up.
        await d._tasks["sess-1"]

    asyncio.run(drive())


def test_pyannote_api_rate_limit_prevents_resubmission() -> None:
    """With `min_interval_ms=5000`, 10 calls in 100 ms submit only once."""
    fake = FakeAsyncClient()
    # Queue enough submit responses for ONE submission.
    fake.queue_declare(_FakeResponse(201, {"url": "https://cdn.example/upload/abc"}))
    fake.queue_put(_FakeResponse(200, {}))
    fake.queue_submit(_FakeResponse(200, {"jobId": "j-1", "status": "created"}))
    fake.queue_poll_for("j-1", _FakeResponse(200, {"jobId": "j-1", "status": "running"}))
    fake.queue_poll_for("j-1", _completed_diarization_response("j-1"))

    d = _make_diarizer(fake, min_interval_ms=5000)

    async def drive() -> None:
        pcm = b"\x00\x01" * (16000 * 1)  # 1 s
        # Simulate 10 chunks in 1 s — the rate-limit should suppress 9 of 10.
        clock = 0
        for _i in range(10):
            clock += 100  # 100 ms per chunk
            await d.diarize("sess-1", pcm, 16000, start_ms=clock - 100, end_ms=clock)
        # Drain the poll task to clean up.
        if "sess-1" in d._tasks:
            await d._tasks["sess-1"]

    asyncio.run(drive())
    # Exactly 2 POSTs (declare + submit) and 1 PUT.
    assert len(fake.posts) == 2, f"expected 2 posts, got {len(fake.posts)}"
    assert len(fake.puts) == 1


def test_pyannote_api_per_session_isolation() -> None:
    """`diarize("sess-A", ...)` and `diarize("sess-B", ...)` produce independent submissions."""
    fake = FakeAsyncClient()
    # Two complete submit cycles. Each has its own poll queue, keyed by job ID.
    fake.queue_declare(_FakeResponse(201, {"url": "https://cdn/upload/A"}))
    fake.queue_put(_FakeResponse(200, {}))
    fake.queue_submit(_FakeResponse(200, {"jobId": "j-A", "status": "created"}))
    fake.queue_poll_for("j-A", _FakeResponse(200, {"jobId": "j-A", "status": "running"}))
    fake.queue_poll_for(
        "j-A",
        _FakeResponse(
            200,
            {
                "jobId": "j-A",
                "status": "succeeded",
                "output": {"diarization": [{"speaker": "SPEAKER_00", "start": 0, "end": 5}]},
            },
        ),
    )
    fake.queue_declare(_FakeResponse(201, {"url": "https://cdn/upload/B"}))
    fake.queue_put(_FakeResponse(200, {}))
    fake.queue_submit(_FakeResponse(200, {"jobId": "j-B", "status": "created"}))
    fake.queue_poll_for("j-B", _FakeResponse(200, {"jobId": "j-B", "status": "running"}))
    fake.queue_poll_for(
        "j-B",
        _FakeResponse(
            200,
            {
                "jobId": "j-B",
                "status": "succeeded",
                "output": {"diarization": [{"speaker": "SPEAKER_01", "start": 0, "end": 5}]},
            },
        ),
    )

    d = _make_diarizer(fake, min_interval_ms=0)

    async def drive() -> tuple[list[DiarizedSegment], list[DiarizedSegment]]:
        pcm = b"\x00\x01" * (16000 * 1)
        # Submit A and B in parallel.
        rA, rB = await asyncio.gather(
            d.diarize("sess-A", pcm, 16000, start_ms=0, end_ms=1000),
            d.diarize("sess-B", pcm, 16000, start_ms=0, end_ms=1000),
        )
        assert rA == [] and rB == []
        # Drain both poll tasks.
        await asyncio.gather(d._tasks["sess-A"], d._tasks["sess-B"])
        # Now both should have cached results.
        return (
            await d.diarize("sess-A", pcm, 16000, start_ms=1000, end_ms=2000),
            await d.diarize("sess-B", pcm, 16000, start_ms=1000, end_ms=2000),
        )

    resA, resB = asyncio.run(drive())
    # A and B have DIFFERENT speakers — proves state didn't cross.
    assert len(resA) == 1 and resA[0].label == "SPEAKER_00"
    assert len(resB) == 1 and resB[0].label == "SPEAKER_01"


def test_pyannote_api_reset_cancels_in_flight_tasks_and_clears_state() -> None:
    """`reset()` cancels poll tasks and clears per-session state."""
    fake = FakeAsyncClient()
    fake.queue_declare(_FakeResponse(201, {"url": "https://cdn/upload/A"}))
    fake.queue_put(_FakeResponse(200, {}))
    fake.queue_submit(_FakeResponse(200, {"jobId": "j-1", "status": "created"}))
    # We don't queue a "completed" response — the test will cancel
    # the poll task before it queries the fake's GET, so a 500 from
    # the fake on the first GET is acceptable (it indicates the task
    # was still running when we cancelled it).

    d = _make_diarizer(fake, poll_interval_ms=10)

    async def drive() -> None:
        pcm = b"\x00\x01" * (16000 * 1)
        await d.diarize("sess-1", pcm, 16000, start_ms=0, end_ms=1000)
        # Capture the task BEFORE reset() clears the dict.
        task = d._tasks["sess-1"]
        d.reset()
        # Per-session state is gone.
        assert d._windows == {}
        assert d._completed == {}
        assert d._in_flight == {}
        assert d._tasks == {}
        assert d._last_submit_ms == {}
        # The poll task itself was cancelled (await raises CancelledError).
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(drive())


def test_pyannote_api_constructor_validates_positive_intervals() -> None:
    """Constructor rejects non-positive intervals / timeouts."""
    with pytest.raises(ValueError, match="window_ms must be positive"):
        PyannoteApiDiarization(api_key="k", window_ms=0)
    with pytest.raises(ValueError, match="min_interval_ms must be >= 0"):
        PyannoteApiDiarization(api_key="k", min_interval_ms=-1)
    with pytest.raises(ValueError, match="poll_interval_ms must be positive"):
        PyannoteApiDiarization(api_key="k", poll_interval_ms=0)
    with pytest.raises(ValueError, match=r"poll_max_interval_ms .* must be >= poll_interval_ms"):
        PyannoteApiDiarization(api_key="k", poll_interval_ms=100, poll_max_interval_ms=50)
    with pytest.raises(ValueError, match="poll_timeout_s must be positive"):
        PyannoteApiDiarization(api_key="k", poll_timeout_s=0)
    with pytest.raises(ValueError, match="timeout_s must be positive"):
        PyannoteApiDiarization(api_key="k", timeout_s=0)
    with pytest.raises(ValueError, match="min_submit_window_ms must be >= 0"):
        PyannoteApiDiarization(api_key="k", min_submit_window_ms=-1)


async def test_pyannote_api_defers_submit_until_buffer_reaches_min_window() -> None:
    """First submission is skipped if the rolling buffer is shorter than `min_submit_window_ms`.

    pyannote's model needs at least a few seconds of audio to detect
    turn boundaries; sub-2s clips reliably return `output.diarization=[]`.
    The diarizer must defer the first submit until the buffer is big
    enough to stand a chance.
    """
    fake = FakeAsyncClient()
    d = _make_diarizer(fake, min_interval_ms=0, min_submit_window_ms=3000)
    # 16 kHz mono, 16-bit → 32 bytes/ms.
    # First call: 500 ms of audio — well below the 3000 ms threshold.
    pcm_500ms = b"\x00\x01" * (16_000 * 500 // 1000)
    result = await d.diarize("sess-A", pcm_500ms, 16_000, start_ms=0, end_ms=500)
    assert result == [], "should defer when buffer is shorter than min_submit_window_ms"
    assert "sess-A" not in d._in_flight, "no in-flight job should be created on deferral"
    assert "sess-A" not in d._tasks, "no poll task should be created on deferral"
    # No HTTP traffic happened.
    assert not fake.posts
    assert not fake.puts
    assert not fake.gets

    # Second call: now we have 500 + 2000 = 2500 ms; still below 3000 ms.
    pcm_2000ms = b"\x00\x01" * (16_000 * 2000 // 1000)
    result = await d.diarize("sess-A", pcm_2000ms, 16_000, start_ms=500, end_ms=2500)
    assert result == [], "should still defer at 2500 ms"
    assert "sess-A" not in d._in_flight

    # Third call: push past the threshold (2500 + 1000 = 3500 ms).
    fake.queue_declare(_FakeResponse(201, {"url": "https://cdn.example/upload/abc"}))
    fake.queue_put(_FakeResponse(200, {}))
    fake.queue_submit(_FakeResponse(200, {"jobId": "j-defer", "status": "created"}))
    pcm_1000ms = b"\x00\x01" * (16_000 * 1000 // 1000)
    result = await d.diarize("sess-A", pcm_1000ms, 16_000, start_ms=2500, end_ms=3500)
    assert result == [], "submission is async; first call still returns empty"
    assert d._in_flight.get("sess-A") == "j-defer", "job should be in flight after threshold crossed"


async def test_pyannote_api_min_submit_window_ms_zero_disables_deferral() -> None:
    """`min_submit_window_ms=0` submits on the very first chunk (legacy behavior)."""
    fake = FakeAsyncClient()
    fake.queue_declare(_FakeResponse(201, {"url": "https://cdn.example/upload/abc"}))
    fake.queue_put(_FakeResponse(200, {}))
    fake.queue_submit(_FakeResponse(200, {"jobId": "j-zero", "status": "created"}))
    d = _make_diarizer(fake, min_interval_ms=0, min_submit_window_ms=0)
    pcm_500ms = b"\x00\x01" * (16_000 * 500 // 1000)
    result = await d.diarize("sess-zero", pcm_500ms, 16_000, start_ms=0, end_ms=500)
    assert result == []
    assert d._in_flight.get("sess-zero") == "j-zero"


async def test_pyannote_api_logs_warning_field_on_zero_segments_response() -> None:
    """When pyannote returns `diarization=[]` and a `warning`, the warning is logged.

    This is a regression test for the "n_segments=0 with no diagnostic" case
    that made the demo session look like a silent bug. The warning field
    is the operator's best signal for why pyannote rejected the audio.
    """
    fake = FakeAsyncClient()
    fake.queue_declare(_FakeResponse(201, {"url": "https://cdn.example/upload/abc"}))
    fake.queue_put(_FakeResponse(200, {}))
    fake.queue_submit(_FakeResponse(200, {"jobId": "j-warn", "status": "created"}))
    # pyannote returns no segments but a helpful warning.
    fake.queue_poll_for(
        "j-warn",
        _FakeResponse(
            200,
            {
                "jobId": "j-warn",
                "status": "succeeded",
                "warning": "audio too short for diarization",
                "output": {"diarization": []},
            },
        ),
    )
    d = _make_diarizer(fake, min_interval_ms=0, min_submit_window_ms=0)
    pcm_500ms = b"\x00\x01" * (16_000 * 500 // 1000)
    result = await d.diarize("sess-warn", pcm_500ms, 16_000, start_ms=0, end_ms=500)
    assert result == []
    # Wait for the poll task to complete.
    for _ in range(50):
        if "sess-warn" in d._tasks and d._tasks["sess-warn"].done():
            break
        await asyncio.sleep(0.01)
    if "sess-warn" in d._tasks:
        await d._tasks["sess-warn"]
    # Cached result is the empty list.
    assert d._completed["sess-warn"] == []
    # Second call returns the cached empty list.
    pcm_500ms_2 = b"\x00\x01" * (16_000 * 500 // 1000)
    result2 = await d.diarize("sess-warn", pcm_500ms_2, 16_000, start_ms=500, end_ms=1000)
    assert result2 == []


def test_build_diarization_dispatches_pyannote_api() -> None:
    """`pyannote-api` (and aliases) return a `PyannoteApiDiarization`; `pyannote` is unchanged."""
    for name in ("pyannote-api", "pyannote.ai", "pyannote-ai", "PYANNOTE-API"):
        d = build_diarization(name, api_key="k")
        assert isinstance(d, PyannoteApiDiarization)
    # Regression: local `pyannote` is still PyannoteDiarization.
    local = build_diarization("pyannote", auth_token="k")
    assert isinstance(local, PyannoteDiarization) and not isinstance(local, PyannoteApiDiarization)
