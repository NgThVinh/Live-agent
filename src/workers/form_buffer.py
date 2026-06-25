"""Per-session gatekeeper buffer + trigger evaluation.

Pure data structure: holds the in-memory list of pending transcript
segments for one session, decides when to flush, and produces the
released segment list on flush. No broker, no LLM, no async — easy
to unit-test.

Trigger conditions (in priority order):
  1. FORCE        — `force_flush()` was called (e.g. session close).
  2. N_TURNS      — buffer holds N segments.
  3. SPEAKER_CHANGE — most recent segment is from a different speaker.
  4. TIMEOUT      — age since first buffered segment >= `max_buffer_ms`.
  5. KEYWORD      — most recent segment text contains any keyword.

Priority order: FORCE > N_TURNS > SPEAKER_CHANGE > TIMEOUT > KEYWORD.
This matches the spec. A higher-priority condition always wins when
multiple fire on the same evaluation.
"""

from __future__ import annotations

import time
from enum import Enum

from src.schemas.transcript import TranscriptSegment


class ReleaseReason(str, Enum):
    """Why `should_release()` returned non-None."""

    FORCE = "force"
    N_TURNS = "n_turns"
    SPEAKER_CHANGE = "speaker_change"
    TIMEOUT = "timeout"
    KEYWORD = "keyword"


class FormBuffer:
    """Per-session held transcript segments + trigger evaluation."""

    def __init__(
        self,
        *,
        n_turns: int,
        max_buffer_ms: int,
        keywords: list[str],
        speaker_change_triggers: bool,
    ) -> None:
        self._n_turns = n_turns
        self._max_buffer_ms = max_buffer_ms
        self._keywords = [k.lower() for k in keywords if k]
        self._speaker_change_triggers = speaker_change_triggers
        self._segments: list[TranscriptSegment] = []
        self._first_appended_at_ms: int | None = None
        self._force = False

    @property
    def is_empty(self) -> bool:
        return len(self._segments) == 0

    def append(self, seg: TranscriptSegment) -> None:
        if self._first_appended_at_ms is None:
            self._first_appended_at_ms = int(time.time() * 1000)
        self._segments.append(seg)

    def force_flush(self) -> None:
        self._force = True

    def should_release(self, *, now_ms: int | None = None) -> ReleaseReason | None:
        # FORCE wins regardless of buffer state so the worker can
        # drain on session close even if the buffer is empty (no-op).
        if self._force:
            return ReleaseReason.FORCE
        if not self._segments:
            return None
        if len(self._segments) >= self._n_turns:
            return ReleaseReason.N_TURNS
        if self._speaker_change_triggers and len(self._segments) >= 2:
            if self._segments[-1].speaker != self._segments[-2].speaker:
                return ReleaseReason.SPEAKER_CHANGE
        if self._first_appended_at_ms is not None:
            now = now_ms if now_ms is not None else int(time.time() * 1000)
            if (now - self._first_appended_at_ms) >= self._max_buffer_ms:
                return ReleaseReason.TIMEOUT
        if self._matches_keyword(self._segments[-1].text):
            return ReleaseReason.KEYWORD
        return None

    def release(self) -> list[TranscriptSegment]:
        out = self._segments
        self._segments = []
        self._first_appended_at_ms = None
        self._force = False
        return out

    def age_ms(self, *, now_ms: int | None = None) -> int:
        if self._first_appended_at_ms is None:
            return 0
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        return max(0, now - self._first_appended_at_ms)

    def _matches_keyword(self, text: str) -> bool:
        if not self._keywords:
            return False
        lowered = text.lower()
        return any(kw in lowered for kw in self._keywords)
