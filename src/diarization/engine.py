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

The Protocol is intentionally narrow so hosted impls (AssemblyAI,
pyannote.ai, Deepgram) can drop in later with no orchestrator changes.

The pure helper `pick_dominant_speaker` is the alignment algorithm
shared by all impls: max-overlap, tie-break by earliest start, returns
`None` on empty / disjoint.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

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
        name: `noop` | `pyannote`. Mirrors `build_vad` / `build_stt_engine`.
        kwargs: Forwarded to the implementation's `__init__`. The
            `pyannote` backend accepts `model=`, `auth_token=`,
            `window_ms=`, `min_interval_ms=`, `sample_rate=`.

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
    raise ValueError(
        f"Unknown diarization backend {name!r}. Expected 'noop' or 'pyannote'."
    )


__all__ = [
    "DiarizationEngine",
    "DiarizedSegment",
    "NoopDiarization",
    "PyannoteDiarization",
    "StubDiarization",
    "build_diarization",
    "pick_dominant_speaker",
]
