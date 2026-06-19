"""Speaker diarization engines.

A `DiarizationEngine` consumes PCM audio and returns a list of
`DiarizedSegment` — labelled time ranges (e.g. `SPEAKER_00`,
`SPEAKER_01`, …). The orchestrator in `BatchSttOrchestrator` uses the
output to override `chunk.speaker` on emitted `TranscriptSegment`s so
downstream `RoleMapper` and the CopilotWorker see real per-speaker turns.

Implementations in this module:

  * `NoopDiarization`     — returns `[]`. Default for tests + offline dev.
  * `StubDiarization`     — in-memory, returns pre-loaded ranges. Useful
                            for tests and offline dev (deterministic).
  * `PyannoteDiarization` — wraps `pyannote.audio.Pipeline.from_pretrained`.
                            Lazy-imports pyannote; per-session rolling
                            PCM window; rate-limit is owned by the
                            caller (the orchestrator).
  * `PyannoteApiDiarization` — hosted pyannote.ai HTTP API. Job-submission
                            model: `diarize()` submits + returns `[]`
                            immediately; a background `asyncio.Task`
                            polls and writes the result back to per-session
                            state. No model weights, no GPU, no system deps.

The Protocol is intentionally narrow so hosted impls (AssemblyAI,
pyannote.ai, Deepgram) can drop in later with no orchestrator changes.

The pure helper `pick_dominant_speaker` is the alignment algorithm
shared by all impls: max-overlap, tie-break by earliest start, returns
`None` on empty / disjoint.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from src.logger import logger


@dataclass(frozen=True)
class DiarizedSegment:
    """One diarized turn (labelled time range) inside the diarizer's window.

    `start_ms` / `end_ms` are **absolute**, measured from the
    orchestrator's session clock at the moment the diarizer ran — not
    relative to the rolling buffer. The orchestrator passes the
    `start_ms` / `end_ms` of the current STT chunk to `DiarizationEngine.diarize`
    and the returned segments must use the same absolute time base.
    """

    start_ms: int
    end_ms: int
    label: str


@runtime_checkable
class DiarizationEngine(Protocol):
    """Pluggable speaker diarization backend.

    The orchestrator pushes the current chunk's PCM into the diarizer
    on every feed, and the diarizer returns the labelled time ranges
    it knows about — typically for whatever audio it's currently
    holding in its per-session rolling window. The orchestrator aligns
    those ranges to its own STT chunk's `[start_ms, end_ms]` via
    `pick_dominant_speaker`.

    Implementations may be stateful (e.g. `PyannoteDiarization` keeps a
    rolling PCM window per `session_id`) or stateless (e.g.
    `NoopDiarization`).

    The pipeline call is synchronous and CPU/GPU-heavy; async
    implementations are responsible for offloading the call (e.g.
    `asyncio.to_thread`) so they don't block the event loop.
    """

    async def diarize(
        self,
        session_id: str,
        pcm: bytes,
        sample_rate: int,
        *,
        start_ms: int,
        end_ms: int,
    ) -> list[DiarizedSegment]:
        """Return labelled time ranges overlapping the supplied PCM.

        Args:
            session_id: Identifies the session (e.g. for per-session
                rolling windows). The diarizer may use this to keep
                state across calls for the same session.
            pcm: The PCM bytes the orchestrator just appended to its
                STT buffer. The diarizer may push these into its own
                per-session rolling window.
            sample_rate: Hz of `pcm` (typically 16000).
            start_ms: Absolute start time of `pcm` in the session clock
                (matches the orchestrator's `_clock_ms` at call time).
            end_ms: Absolute end time of `pcm` in the session clock.

        Returns:
            A list of `DiarizedSegment` with **absolute** ms timestamps
            (offset by `start_ms` if the impl tracks the rolling
            window internally). May be empty when the diarizer has no
            signal yet (e.g. cold start, no audio).
        """
        ...

    def reset(self) -> None:
        """Drop any internal per-session state. No-op for stateless impls."""
        ...


class NoopDiarization:
    """Diarizer that always returns an empty list.

    Default for tests + offline dev. The orchestrator interprets an
    empty result as "use `chunk.speaker`" — i.e. behaviour is
    identical to the pre-diarization code path.
    """

    async def diarize(  # type: ignore[override]
        self,
        session_id: str,
        pcm: bytes,
        sample_rate: int,
        *,
        start_ms: int,
        end_ms: int,
    ) -> list[DiarizedSegment]:
        return []

    def reset(self) -> None:
        return


class StubDiarization:
    """In-memory diarizer that returns pre-loaded labelled ranges.

    Useful for tests and offline dev where the orchestrator needs
    deterministic speaker labels without a real model. The configured
    ranges are interpreted in the **local** frame of the rolling
    window — they are offset by the call's `start_ms` before being
    returned, so the orchestrator sees absolute ms.

    Args:
        ranges: Iterable of `(start_ms, end_ms, label)` tuples in the
            local frame. Defaults to `[]` (equivalent to
            `NoopDiarization` for the alignment step).
        call_count: Mutable list injected by tests that want to count
            invocations (mirrors the `transcribe_calls` pattern in the
            batch STT unit tests).
    """

    def __init__(
        self,
        ranges: Iterable[tuple[int, int, str]] | None = None,
        *,
        call_count: list[int] | None = None,
    ) -> None:
        self._ranges: list[tuple[int, int, str]] = list(ranges) if ranges is not None else []
        self._call_count = call_count if call_count is not None else []

    async def diarize(  # type: ignore[override]
        self,
        session_id: str,
        pcm: bytes,
        sample_rate: int,
        *,
        start_ms: int,
        end_ms: int,
    ) -> list[DiarizedSegment]:
        self._call_count.append(1)
        return [
            DiarizedSegment(start_ms=r_start + start_ms, end_ms=r_end + start_ms, label=label)
            for r_start, r_end, label in self._ranges
        ]

    def reset(self) -> None:
        return


class PyannoteDiarization:
    """Self-hosted pyannote.audio speaker diarization.

    Lazy-loads `pyannote.audio.Pipeline.from_pretrained(...)` on the
    first `diarize()` call. Per `session_id` keeps a rolling PCM
    window of the last `window_ms` of audio so the pipeline has enough
    context for accurate speaker detection (Pyannote prefers ~10-15 s
    windows).

    The pipeline call is synchronous and CPU/GPU-heavy; we wrap it in
    `asyncio.to_thread` so the orchestrator's event loop is not
    blocked.

    Auth token priority: `auth_token` constructor arg →
    `PYANNOTE_AUTH_TOKEN` env → `HUGGING_FACE_HUB_TOKEN` env → `None`
    (which makes `from_pretrained` use the local HuggingFace cache).

    After load, the pipeline is moved to CUDA if `torch.cuda.is_available()`.

    The class deliberately does NOT rate-limit the pipeline call —
    that decision is owned by the orchestrator (via
    `BatchSttOrchestrator._refresh_diarizer`) so the diarizer stays a
    pure function on its inputs.

    Args:
        model: HuggingFace model id. Default
            `pyannote/speaker-diarization-3.1`.
        auth_token: HuggingFace token. Falls back to env vars
            `PYANNOTE_AUTH_TOKEN` / `HUGGING_FACE_HUB_TOKEN` if blank.
        window_ms: Length of the rolling PCM window per session. The
            pipeline is run over the most recent `window_ms` of audio
            on every diarize() call (subject to the orchestrator's
            own rate-limit). Default 12000.
        min_interval_ms: Not used by this class — kept for protocol
            symmetry / future use. The orchestrator reads its own
            copy from settings.
        sample_rate: Hz of incoming PCM. Default 16000.
    """

    def __init__(
        self,
        *,
        model: str = "pyannote/speaker-diarization-3.1",
        auth_token: str = "",
        window_ms: int = 12000,
        min_interval_ms: int = 1000,
        sample_rate: int = 16000,
    ) -> None:
        if window_ms <= 0:
            raise ValueError(f"window_ms must be positive, got {window_ms}")
        self._model = model
        self._auth_token = auth_token
        self._window_ms = window_ms
        self._min_interval_ms = min_interval_ms  # currently unused; kept for API symmetry
        self._sample_rate = sample_rate
        self._pipeline = None  # lazy; loaded on first diarize() call
        # Per-session rolling PCM buffer (keyed by session_id) + the
        # absolute start time of that buffer in the orchestrator's clock.
        self._windows: dict[str, tuple[bytearray, int]] = {}

    async def diarize(  # type: ignore[override]
        self,
        session_id: str,
        pcm: bytes,
        sample_rate: int,
        *,
        start_ms: int,
        end_ms: int,
    ) -> list[DiarizedSegment]:
        self._ensure_pipeline()
        # Append the new chunk to this session's rolling buffer.
        buf, buf_origin_ms = self._windows.get(session_id, (bytearray(), start_ms))
        buf.extend(pcm)
        # Trim to the last `window_ms` of audio. The buffer is PCM16 mono
        # at `sample_rate` Hz → 2 bytes per sample.
        keep_bytes = int(self._window_ms * sample_rate * 2 / 1000)
        if len(buf) > keep_bytes:
            del buf[: len(buf) - keep_bytes]
            buf_origin_ms = end_ms - self._window_ms
        self._windows[session_id] = (buf, buf_origin_ms)

        if not buf:
            return []

        # Convert PCM16 mono to float32 numpy in [-1, 1]; pyannote 3.x
        # expects that shape.
        try:
            import numpy as np
        except ImportError as e:  # pragma: no cover — guarded by [diarization] extra
            logger.error("PyannoteDiarization: numpy is required: {}", e)
            raise

        audio = np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768.0
        pipeline_input = {"waveform": audio, "sample_rate": sample_rate}

        # The pipeline call is synchronous and heavy → offload to a thread
        # so the event loop is not blocked.
        annotation = await asyncio.to_thread(self._pipeline, pipeline_input)

        out: list[DiarizedSegment] = []
        # `itertracks(yield_label=True)` yields `(Segment, Track, label)`;
        # `Segment.start` / `Segment.end` are floats in **seconds**.
        for segment, _track, label in annotation.itertracks(yield_label=True):
            out.append(
                DiarizedSegment(
                    start_ms=int(segment.start * 1000) + buf_origin_ms,
                    end_ms=int(segment.end * 1000) + buf_origin_ms,
                    label=str(label),
                )
            )
        return out

    def reset(self) -> None:
        """Drop all per-session rolling windows."""
        self._windows.clear()

    def _ensure_pipeline(self) -> None:
        if self._pipeline is not None:
            return
        # Lazy import — `pyannote.audio` is a heavy dep guarded by the
        # `[diarization]` extra. Importing this module should NOT load
        # pyannote; only constructing AND calling diarize() on a
        # `PyannoteDiarization` does.
        from pyannote.audio import Pipeline  # type: ignore[import-untyped]

        token = self._auth_token or os.environ.get("PYANNOTE_AUTH_TOKEN", "") or os.environ.get(
            "HUGGING_FACE_HUB_TOKEN", ""
        )
        logger.info("PyannoteDiarization loading pipeline model={!r}", self._model)
        self._pipeline = Pipeline.from_pretrained(
            self._model,
            use_auth_token=token or None,
        )
        # Move to GPU if available. Pyannote handles the rest.
        try:
            import torch  # type: ignore[import-untyped]

            if torch.cuda.is_available():
                self._pipeline.to(torch.device("cuda"))
                logger.info("PyannoteDiarization moved pipeline to CUDA")
        except ImportError:
            pass


class PyannoteApiDiarization:
    """Hosted pyannote.ai API diarization.

    Uses the public pyannote.ai job-submission API
    ([docs.pyannote.ai](https://docs.pyannote.ai/)) instead of running
    the model in-process. No model weights, no GPU, no system deps —
    works in the default lean Docker image.

    **Flow** (one full submission):

    1. `POST /v1/media/input` with `{"url": "media://<key>"}` → pre-signed PUT URL
    2. `PUT <pre-signed>` with the raw PCM bytes
    3. `POST /v1/diarize` with `{"url": "media://<key>"}` → `{"jobId", "status"}`
    4. `GET /v1/jobs/{jobId}` (poll with exp backoff) until
       `status == "succeeded"`; `output.diarization[]` is
       `[{speaker, start, end}, …]` in seconds.

    **Latency model**: hosted jobs take 5-30 s. `diarize()` is therefore
    **fire-and-forget** — it submits + returns `[]` immediately and
    spawns a background `asyncio.Task` that polls. The result is written
    to per-session state when the poll completes; subsequent
    `diarize()` calls for the same session return the cached result.
    The orchestrator's `pick_dominant_speaker` handles staleness
    correctly: the cached result has absolute timestamps from when the
    audio was captured, so it lines up with the next ~`window_ms` of
    STT chunks and goes stale after that.

    **Rate-limit semantics** differ from the local impl: the
    `min_interval_ms` kwarg is "minimum gap between *submissions*",
    not between completed calls. Default is `5000` (vs `1000` for the
    local impl) to avoid queueing 30+ in-flight jobs per session.
    The setting is still `STT_BATCH_DIARIZATION_MIN_INTERVAL_MS` — the
    impl just interprets it differently.

    **Auth**: `Authorization: Bearer <api_key>` on every call. Priority:
    `api_key=` constructor arg → `PYANNOTE_API_KEY` env →
    `STT_BATCH_DIARIZATION_API_KEY` setting. A blank key lets the
    upstream 401 — better to fail loud than silent.

    **Errors are swallowed**: the orchestrator's `_refresh_diarizer`
    already catches + falls back to `chunk.speaker`. `reset()` cancels
    any in-flight poll tasks and clears per-session state.

    Args:
        api_key: pyannote.ai Bearer token.
        base_url: API root. Default `https://api.pyannote.ai`.
        model: Hosted model id. Default `precision-2` (the only
            production-grade option; `community-1` is the open baseline).
        window_ms: Per-session rolling PCM window. The pipeline is
            run over the most recent `window_ms` of audio on every
            submission. Default 12000.
        min_interval_ms: Minimum gap between job submissions per
            session. Default 5000.
        poll_interval_ms: Initial poll interval. Default 1000.
        poll_max_interval_ms: Cap on exp-backoff. Default 5000.
        poll_timeout_s: Give up on a job after this long. Default 120.
        timeout_s: Per-HTTP-call timeout. Default 30.
        min_submit_window_ms: Skip the first submission until the rolling
            buffer has at least this much audio. pyannote's model needs a
            few seconds to detect turn boundaries; a 500 ms clip reliably
            returns `output.diarization = []`, wasting a 5-30 s poll slot.
            Default 3000. Set to 0 to disable.
        http_client: Optional `httpx.AsyncClient`-shaped object for
            tests. Mirrors the `OpenAIWhisperEngine` test seam — must
            implement `post`, `put`, `get` returning a response with
            `status_code` and `json()`. If `None`, a fresh
            `httpx.AsyncClient` is created per `_submit` call.
    """

    def __init__(
        self,
        *,
        api_key: str = "",
        model: str = "precision-2",
        base_url: str = "https://api.pyannote.ai",
        window_ms: int = 12000,
        min_interval_ms: int = 5000,
        poll_interval_ms: int = 1000,
        poll_max_interval_ms: int = 5000,
        poll_timeout_s: float = 120.0,
        timeout_s: float = 30.0,
        min_submit_window_ms: int = 3000,
        http_client: Any | None = None,
    ) -> None:
        if window_ms <= 0:
            raise ValueError(f"window_ms must be positive, got {window_ms}")
        if min_interval_ms < 0:
            raise ValueError(f"min_interval_ms must be >= 0, got {min_interval_ms}")
        if min_submit_window_ms < 0:
            raise ValueError(f"min_submit_window_ms must be >= 0, got {min_submit_window_ms}")
        if poll_interval_ms <= 0:
            raise ValueError(f"poll_interval_ms must be positive, got {poll_interval_ms}")
        if poll_max_interval_ms < poll_interval_ms:
            raise ValueError(
                f"poll_max_interval_ms ({poll_max_interval_ms}) must be >= poll_interval_ms ({poll_interval_ms})"
            )
        if poll_timeout_s <= 0:
            raise ValueError(f"poll_timeout_s must be positive, got {poll_timeout_s}")
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")
        # Fall back to the platform env var so a single PYANNOTE_API_KEY
        # can drive multiple deployments.
        self._api_key = api_key or os.environ.get("PYANNOTE_API_KEY", "")
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._window_ms = window_ms
        self._min_interval_ms = min_interval_ms
        self._poll_interval_ms = poll_interval_ms
        self._poll_max_interval_ms = poll_max_interval_ms
        self._poll_timeout_s = poll_timeout_s
        self._timeout_s = timeout_s
        self._min_submit_window_ms = min_submit_window_ms
        self._http_client = http_client  # may be None; we create one per call
        # Per-session state, all keyed by session_id.
        # (rolling_pcm, buf_origin_ms) — absolute time of the buffer's first byte.
        self._windows: dict[str, tuple[bytearray, int]] = {}
        # Most recent completed result (absolute timestamps). Overwritten on each
        # new poll completion. None when no result yet.
        self._completed: dict[str, list[DiarizedSegment]] = {}
        # In-flight job id per session, or None when idle.
        self._in_flight: dict[str, str | None] = {}
        # Background poll task per session. Held so `reset()` can cancel.
        self._tasks: dict[str, asyncio.Task] = {}
        # Last submission clock per session, in absolute ms (matches the
        # orchestrator's session clock). -10**9 forces the first call to submit.
        self._last_submit_ms: dict[str, int] = {}
        logger.info(
            "PyannoteApiDiarization INIT model={!r} base_url={!r} window_ms={} min_interval_ms={} min_submit_window_ms={} has_api_key={}",
            self._model,
            self._base_url,
            self._window_ms,
            self._min_interval_ms,
            self._min_submit_window_ms,
            bool(self._api_key),
        )

    async def diarize(  # type: ignore[override]
        self,
        session_id: str,
        pcm: bytes,
        sample_rate: int,
        *,
        start_ms: int,
        end_ms: int,
    ) -> list[DiarizedSegment]:
        """Submit (or return cached) diarization for the current rolling window.

        Per-call flow:
        1. Append `pcm` to the session's rolling buffer; trim to `window_ms`.
        2. If a completed result is cached for this session, return a **copy**
           (orchestrator consumes it without mutating our state).
        3. If a job is already in flight for this session, return `[]`.
        4. If we submitted within the last `min_interval_ms`, return `[]`.
        5. Otherwise: submit (3 HTTP calls) and spawn a background poll task.
           Return `[]`.
        """
        # 1. Rolling buffer.
        buf, buf_origin_ms = self._windows.get(session_id, (bytearray(), start_ms))
        buf.extend(pcm)
        keep_bytes = int(self._window_ms * sample_rate * 2 / 1000)  # PCM16 mono = 2 bytes/sample
        if len(buf) > keep_bytes:
            del buf[: len(buf) - keep_bytes]
            buf_origin_ms = end_ms - self._window_ms
        self._windows[session_id] = (buf, buf_origin_ms)

        # 2. Return cached result if any.
        cached = self._completed.get(session_id)
        if cached is not None:
            return list(cached)

        # 3. If a job is in flight, return [] — orchestrator falls back to chunk.speaker.
        if self._in_flight.get(session_id) is not None:
            return []

        # 4. Rate-limit. First call always submits (last_submit = -10**9).
        last = self._last_submit_ms.get(session_id, -10**9)
        if (end_ms - last) < self._min_interval_ms:
            return []

        # 4b. Don't submit tiny initial buffers. The first call usually
        # fires when the orchestrator has only ~1s of audio (one chunk),
        # which is far too short for the diarization model to find
        # boundaries. Skip and wait for the rolling window to fill.
        buf_duration_ms = end_ms - buf_origin_ms
        if buf_duration_ms < self._min_submit_window_ms:
            logger.debug(
                "PyannoteApiDiarization defer submit (buffer too short) session={} buf_ms={} min_ms={}",
                session_id,
                buf_duration_ms,
                self._min_submit_window_ms,
            )
            return []

        # 5. Submit + spawn poll task.
        # Capture the bytes once — the buffer can be mutated by future calls
        # before the poll task reads them.
        snapshot = bytes(buf)
        try:
            job_id = await self._submit(snapshot, sample_rate)
        except Exception as e:
            logger.warning(
                "PyannoteApiDiarization submit failed for session={} (falling back to chunk.speaker): {!r}",
                session_id,
                e,
            )
            return []

        if job_id is None:
            # Submit was a no-op (e.g. empty buffer). Nothing to do.
            return []

        self._in_flight[session_id] = job_id
        self._last_submit_ms[session_id] = end_ms
        task = asyncio.create_task(
            self._poll(session_id, job_id, sample_rate, buf_origin_ms),
            name=f"pyannote-api-poll-{session_id}-{job_id[:8]}",
        )
        self._tasks[session_id] = task
        # Auto-remove from `_tasks` when done so we don't leak references.
        task.add_done_callback(lambda t, sid=session_id: self._tasks.pop(sid, None))
        return []

    async def _submit(self, pcm: bytes, sample_rate: int) -> str | None:
        """Submit a diarization job. Returns the `jobId` on success, `None` on no-op.

        Three HTTP calls in sequence:
        1. `POST /v1/media/input` with `{"url": "media://<key>"}` → pre-signed PUT URL
        2. `PUT <pre-signed>` with the raw PCM bytes
        3. `POST /v1/diarize` with `{"url": "media://<key>", "model": ...}` → jobId

        All three calls share one `httpx.AsyncClient` to amortise the TLS
        handshake. The PCM is wrapped in a minimal WAV header (pyannote
        expects a recognizable container — raw PCM is not accepted).
        """
        if not pcm:
            return None
        if not self._api_key:
            # Defer the error to the first HTTP call so the operator sees
            # a real 401 in the logs (more actionable than a startup crash).
            logger.warning("PyannoteApiDiarization: api_key is blank; upstream will return 401")

        import httpx

        # Wrap PCM16 mono in a WAV header. Pyannote's hosted API expects
        # a recognizable container; raw PCM is rejected.
        wav_bytes = _wrap_pcm_as_wav(pcm, sample_rate)
        # A media:// key. We use a stable-ish per-call handle (timestamp
        # + random suffix). The 24h retention means we never exhaust
        # quota in practice.
        import uuid

        media_key = f"sessions/{uuid.uuid4().hex}.wav"
        media_url = f"media://{media_key}"
        headers = {"Authorization": f"Bearer {self._api_key}"}

        # Helper for the conditional httpx client.
        client_cm = (
            self._http_client if self._http_client is not None
            else _null_cm(httpx.AsyncClient(timeout=self._timeout_s))
        )

        async with client_cm as client:
            # 1. Declare the media handle.
            decl = await client.post(
                f"{self._base_url}/v1/media/input",
                json={"url": media_url},
                headers=headers,
            )
            if decl.status_code >= 400:
                raise RuntimeError(
                    f"PyannoteApiDiarization: declare failed status={decl.status_code} body={decl.text[:200]!r}"
                )
            presigned = decl.json().get("url")
            if not presigned:
                raise RuntimeError("PyannoteApiDiarization: declare response missing 'url'")

            # 2. PUT the audio bytes. The pre-signed URL is to a CDN, not
            # the pyannote API host — same client, different origin.
            put_resp = await client.put(
                presigned,
                content=wav_bytes,
                headers={"Content-Type": "audio/wav"},
            )
            if put_resp.status_code >= 400:
                raise RuntimeError(
                    f"PyannoteApiDiarization: upload failed status={put_resp.status_code} body={put_resp.text[:200]!r}"
                )

            # 3. Submit the diarize job.
            submit = await client.post(
                f"{self._base_url}/v1/diarize",
                json={"url": media_url, "model": self._model},
                headers=headers,
            )
            if submit.status_code >= 400:
                raise RuntimeError(
                    f"PyannoteApiDiarization: diarize submit failed status={submit.status_code} body={submit.text[:200]!r}"
                )
            job_id = submit.json().get("jobId")
            if not job_id:
                raise RuntimeError("PyannoteApiDiarization: diarize submit response missing 'jobId'")
            return job_id

    async def _poll(
        self,
        session_id: str,
        job_id: str,
        sample_rate: int,
        buf_origin_ms: int,
    ) -> None:
        """Background poller. Writes the result to `self._completed[session_id]`.

        Exits on terminal status (`succeeded` / `failed` / `canceled`) or
        timeout. Errors are caught and logged — `_poll` never raises.
        """
        t0 = time.perf_counter()
        interval = float(self._poll_interval_ms) / 1000.0
        max_interval = float(self._poll_max_interval_ms) / 1000.0
        timeout = float(self._poll_timeout_s)
        headers = {"Authorization": f"Bearer {self._api_key}"}
        url = f"{self._base_url}/v1/jobs/{job_id}"
        try:
            while True:
                elapsed = time.perf_counter() - t0
                if elapsed >= timeout:
                    logger.warning(
                        "PyannoteApiDiarization poll timeout session={} job_id={} elapsed_s={:.1f}",
                        session_id,
                        job_id,
                        elapsed,
                    )
                    return
                # Sleep first (the job is unlikely to be done on the first poll).
                await asyncio.sleep(interval)
                try:
                    if self._http_client is not None:
                        resp = await self._http_client.get(url, headers=headers)
                    else:
                        import httpx

                        async with httpx.AsyncClient(timeout=self._timeout_s) as client:
                            resp = await client.get(url, headers=headers)
                except Exception as e:
                    logger.warning(
                        "PyannoteApiDiarization poll HTTP error session={} job_id={}: {!r}",
                        session_id,
                        job_id,
                        e,
                    )
                    interval = min(interval * 1.5, max_interval)
                    continue
                status = resp.status_code
                if status >= 400:
                    logger.warning(
                        "PyannoteApiDiarization poll HTTP status={} session={} job_id={} body={!r}",
                        status,
                        session_id,
                        job_id,
                        resp.text[:200],
                    )
                    return  # non-retryable for the POC
                body = resp.json()
                job_status = body.get("status")
                if job_status in ("succeeded", "failed", "canceled"):
                    if job_status != "succeeded":
                        logger.warning(
                            "PyannoteApiDiarization job ended status={!r} session={} job_id={} warning={!r}",
                            job_status,
                            session_id,
                            job_id,
                            body.get("warning"),
                        )
                        return
                    # Parse output.diarization → DiarizedSegment, offset by buf_origin_ms.
                    output = body.get("output") or {}
                    raw_segs = output.get("diarization") or []
                    segs: list[DiarizedSegment] = []
                    for s in raw_segs:
                        try:
                            label = str(s["speaker"])
                            start_ms = round(float(s["start"]) * 1000) + buf_origin_ms
                            end_ms = round(float(s["end"]) * 1000) + buf_origin_ms
                        except (KeyError, TypeError, ValueError) as parse_err:
                            logger.warning(
                                "PyannoteApiDiarization: bad segment {!r} ({!r})",
                                s,
                                parse_err,
                            )
                            continue
                        if end_ms <= start_ms:
                            continue
                        segs.append(DiarizedSegment(start_ms=start_ms, end_ms=end_ms, label=label))
                    self._completed[session_id] = segs
                    dt = time.perf_counter() - t0
                    # Surface pyannote's `warning` field on every completion
                    # (and especially loudly when no segments were found, since
                    # the model may have rejected the audio for a real reason
                    # — e.g. "audio too short" — that the operator can act on).
                    response_warning = body.get("warning")
                    if not segs:
                        if response_warning:
                            logger.warning(
                                "PyannoteApiDiarization poll done (no segments) session={} job_id={} dt_s={:.2f} warning={!r}",
                                session_id,
                                job_id,
                                dt,
                                response_warning,
                            )
                        else:
                            logger.warning(
                                "PyannoteApiDiarization poll done (no segments, no warning from pyannote) session={} job_id={} dt_s={:.2f}",
                                session_id,
                                job_id,
                                dt,
                            )
                    else:
                        logger.info(
                            "PyannoteApiDiarization poll done session={} job_id={} n_segments={} dt_s={:.2f} warning={!r}",
                            session_id,
                            job_id,
                            len(segs),
                            dt,
                            response_warning,
                        )
                    return
                # pending | created | running → keep polling with exp backoff.
                interval = min(interval * 1.5, max_interval)
        except asyncio.CancelledError:
            logger.debug(
                "PyannoteApiDiarization poll cancelled session={} job_id={}",
                session_id,
                job_id,
            )
            raise
        except Exception as e:
            logger.warning(
                "PyannoteApiDiarization poll crashed session={} job_id={}: {!r}",
                session_id,
                job_id,
                e,
            )
        finally:
            self._in_flight[session_id] = None

    def reset(self) -> None:
        """Cancel all in-flight poll tasks and clear all per-session state."""
        for task in list(self._tasks.values()):
            if not task.done():
                task.cancel()
        self._windows.clear()
        self._completed.clear()
        self._in_flight.clear()
        self._tasks.clear()
        self._last_submit_ms.clear()


def _wrap_pcm_as_wav(pcm: bytes, sample_rate: int) -> bytes:
    """Wrap raw PCM16 mono bytes in a minimal RIFF/WAVE container.

    Mirrors the helper in `OpenAIWhisperEngine` — kept private here
    rather than imported, to keep the two modules decoupled.
    """
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)  # mono
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


class _null_cm:
    """Async context manager wrapper around an already-instantiated httpx client.

    Lets us write `async with (self._http_client or _null_cm(httpx.AsyncClient(...))) as client:`
    uniformly, where `_null_cm` is a no-op enter/exit around a pre-built client.
    """

    def __init__(self, cm: Any) -> None:
        self._cm = cm

    async def __aenter__(self) -> Any:
        return self._cm

    async def __aexit__(self, *args: Any) -> None:
        return None


def pick_dominant_speaker(
    segments: list[DiarizedSegment],
    start_ms: int,
    end_ms: int,
) -> str | None:
    """Return the label of the segment with the largest overlap with `[start_ms, end_ms]`.

    Tie-break: earliest `start_ms` wins. Returns `None` if `segments`
    is empty or all segments are disjoint from the query window (every
    overlap is 0 ms).

    Used by `BatchSttOrchestrator` to assign `speaker` on emitted
    `TranscriptSegment`s — when this returns `None` the orchestrator
    falls back to `chunk.speaker` (the audio source's raw label).
    """
    if not segments:
        return None
    best_label: str | None = None
    best_overlap = 0
    best_start: int | None = None
    for seg in segments:
        overlap = max(0, min(seg.end_ms, end_ms) - max(seg.start_ms, start_ms))
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = seg.label
            best_start = seg.start_ms
        elif overlap == best_overlap and overlap > 0 and (best_start is None or seg.start_ms < best_start):
            best_label = seg.label
            best_start = seg.start_ms
    return best_label


def build_diarization(name: str, **kwargs) -> DiarizationEngine:
    """Build a `DiarizationEngine` by name.

    Args:
        name: `noop` | `pyannote` | `pyannote-api`. Mirrors
            `build_vad` / `build_stt_engine`.
            - `noop` returns `NoopDiarization`.
            - `pyannote` (alias `pyannote-audio`) returns the local
              self-hosted `PyannoteDiarization` (requires the
              `[diarization]` extra).
            - `pyannote-api` (aliases `pyannote.ai`, `pyannote-ai`)
              returns `PyannoteApiDiarization` — the hosted pyannote.ai
              HTTP API. No model weights, no GPU, no system deps.
        kwargs: Forwarded to the implementation's `__init__`. The
            `pyannote` backend accepts `model=`, `auth_token=`,
            `window_ms=`, `min_interval_ms=`, `sample_rate=`. The
            `pyannote-api` backend accepts `api_key=`, `base_url=`,
            `model=`, `window_ms=`, `min_interval_ms=`, plus
            poll/timeout tuning kwargs.

    Returns:
        A `DiarizationEngine` instance (never None).

    Raises:
        ValueError: if `name` is not a recognized diarization backend.
    """
    normalized = name.lower().strip()
    if normalized in ("noop", "none", "off"):
        return NoopDiarization()
    if normalized in ("pyannote", "pyannote-audio"):
        return PyannoteDiarization(**kwargs)
    if normalized in ("pyannote-api", "pyannote.ai", "pyannote-ai", "pyannote_api"):
        return PyannoteApiDiarization(**kwargs)
    raise ValueError(
        f"Unknown diarization backend {name!r}. Expected 'noop', 'pyannote', or 'pyannote-api'."
    )


__all__ = [
    "DiarizationEngine",
    "DiarizedSegment",
    "NoopDiarization",
    "PyannoteApiDiarization",
    "PyannoteDiarization",
    "StubDiarization",
    "build_diarization",
    "pick_dominant_speaker",
]
