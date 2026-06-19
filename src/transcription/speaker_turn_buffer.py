"""Speaker-turn desegmenter.

Aggregates the per-chunk `TranscriptSegment`s that any `SttService`
emits into coherent per-speaker utterances (`SpeakerTurn`s). The buffer
sits inside `SttWorker` and is fed every yielded segment; it emits a
`SpeakerTurn` exactly once per `(session_id, speaker)` window when the
backend signals end-of-utterance (`kind="final"`).

Why a buffer?
-------------
Modern streaming STT APIs split on what they emit per interim result:

* **Delta style** — only the new text since the previous segment for
  the same speaker. Zipformer (sherpa-onnx's `recognizer.get_result`)
  and the raw `parts[].text` event from Gemini Live API work this way.
* **Full hypothesis** — the cumulative text up to this chunk. Deepgram
  (`msg.channel.alternatives[0].transcript` per `Results` frame) and
  `BatchSttService` (via `TextStitcher.merge`) work this way.

`TextStitcher.merge(prior, new)` already handles BOTH shapes correctly
(it detects word-prefix overlap and keeps the longer hypothesis, or
just concatenates for non-overlapping deltas), so the buffer
normalizes both backend emission shapes into the same `SpeakerTurn.text`.

Broker contract
---------------
After this buffer is integrated into `SttWorker.run()`, the broker's
`topic_transcript.*` topic carries exactly one stitched segment per
speaker turn. The published `TranscriptSegment` has NO `kind` marker
(the field becomes optional on the schema) and NO `is_final` flag
(broker contract guarantees every published segment is the final
stitched turn for its `(session_id, speaker)` window).

This module is pure-Python (no broker, no async) and is therefore safe
to share across async contexts; the buffer instance itself is owned by
a single `SttWorker` task and is single-threaded per session.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.schemas.transcript import SpeakerRole, TranscriptSegment
from src.transcription.batch_stt import TextStitcher


@dataclass(frozen=True)
class SpeakerTurn:
    """A coherent per-speaker utterance ready for the LLM context.

    Assembled from one or more `TranscriptSegment(kind="partial")`
    (accumulated via `TextStitcher.merge()` — works for both delta
    and full-hypothesis emission shapes) plus the matching
    `TranscriptSegment(kind="final")` for the same `(session_id,
    speaker)`. May also be produced by `flush_session()` at
    session-end from a pending partial alone.

    There is no `is_complete` / `is_final` field — every emitted
    `SpeakerTurn` is, by construction, the final stitched output for
    its `(session_id, speaker)` window.
    """

    session_id: str
    speaker: str
    speaker_role: SpeakerRole
    text: str
    start_ms: int
    end_ms: int


class SpeakerTurnBuffer:
    """Aggregates per-speaker `TranscriptSegment`s into coherent turns.

    Per `(session_id, speaker)` the buffer ACCUMULATES text across
    `kind="partial"` segments using `TextStitcher.merge()`. This
    handles BOTH backend emission shapes correctly:

    * **Delta-style** (Zipformer, raw Gemini Live API): each
      `kind="partial".text` is just the new text since the previous
      segment. `TextStitcher.merge` joins non-overlapping fragments.
    * **Full-hypothesis** (Deepgram SDK, `BatchSttService`,
      `GeminiSttService` after its internal pre-aggregation): each
      `kind="partial".text` is the cumulative string up to this
      chunk. `TextStitcher.merge` detects word-prefix overlap and
      keeps the newer / longer hypothesis.

    On `kind="final"` the buffer stitches the accumulated text with
    the final text via `TextStitcher.merge()` to produce the
    authoritative complete utterance for the turn. Pending partials
    for OTHER speakers stay buffered until THEIR final arrives.

    Thread-safety: single task per buffer instance — the buffer is
    owned by a single `SttWorker.run()` coroutine and is not designed
    for concurrent access.
    """

    def __init__(self) -> None:
        # (session_id, speaker) -> stitched text via TextStitcher.merge
        self._accumulated_text: dict[tuple[str, str], str] = {}
        # (session_id, speaker) -> (earliest_start_ms, latest_end_ms)
        self._bounds: dict[tuple[str, str], tuple[int, int]] = {}
        # (session_id, speaker) -> latest SpeakerRole seen on a segment
        self._roles: dict[tuple[str, str], SpeakerRole] = {}

    def feed(self, segment: TranscriptSegment) -> Optional[SpeakerTurn]:
        """Feed one segment into the buffer.

        Returns `None` for `kind="partial"` (the text is buffered, no
        turn has completed). Returns a `SpeakerTurn` for `kind="final"`
        (the buffer stitches accumulated text with the final text and
        emits the authoritative complete utterance for this
        `(session_id, speaker)` window). When `kind` is `None`
        (segments constructed by the broker path), the segment is
        treated as final for forward-compat.
        """
        key = (segment.session_id, segment.speaker)
        # Default None → treat as final (forward-compat for the broker
        # path, which constructs segments without a `kind` field).
        if segment.kind == "partial":
            self._feed_partial(key, segment)
            return None
        return self._emit_turn(key, segment)

    def _feed_partial(
        self, key: tuple[str, str], segment: TranscriptSegment
    ) -> None:
        prior_text = self._accumulated_text.get(key, "")
        self._accumulated_text[key] = TextStitcher.merge(prior_text, segment.text)
        start, end = self._bounds.get(
            key, (segment.start_ms, segment.end_ms)
        )
        self._bounds[key] = (
            min(start, segment.start_ms),
            max(end, segment.end_ms),
        )
        self._roles[key] = segment.speaker_role

    def _emit_turn(
        self, key: tuple[str, str], segment: TranscriptSegment
    ) -> SpeakerTurn:
        accumulated = self._accumulated_text.pop(key, "")
        text = TextStitcher.merge(accumulated, segment.text)
        start, _ = self._bounds.pop(
            key, (segment.start_ms, segment.end_ms)
        )
        # The final's role wins — it's the most recent observation
        # for this `(session_id, speaker)` window and the most
        # authoritative point in the turn (the `RoleMapper` re-runs
        # on every yielded segment, so the final may reflect a
        # mid-turn role change).
        self._roles.pop(key, None)
        role = segment.speaker_role
        return SpeakerTurn(
            session_id=segment.session_id,
            speaker=segment.speaker,
            speaker_role=role,
            text=text,
            start_ms=start,
            end_ms=segment.end_ms,
        )

    def flush_session(self, session_id: str) -> list[SpeakerTurn]:
        """At session-end, flush all pending partials as `SpeakerTurn`s.

        The returned turns carry no `is_complete` field — every
        emitted turn is treated uniformly by downstream consumers as
        the final stitched turn for its `(session_id, speaker)`
        window. Best-effort delivery for speakers who were
        mid-utterance when the session ended.
        """
        turns: list[SpeakerTurn] = []
        # Snapshot keys so we can mutate the dict during iteration.
        for (sid, speaker) in [k for k in self._accumulated_text if k[0] == session_id]:
            text = self._accumulated_text.pop((sid, speaker))
            # `_bounds` and `_roles` are populated alongside
            # `_accumulated_text` in `_feed_partial`, so the keys are
            # always in sync; fall back to OTHER / (0,0) defensively.
            start, end = self._bounds.pop((sid, speaker), (0, 0))
            role = self._roles.pop((sid, speaker), SpeakerRole.OTHER)
            turns.append(
                SpeakerTurn(
                    session_id=sid,
                    speaker=speaker,
                    speaker_role=role,
                    text=text,
                    start_ms=start,
                    end_ms=end,
                )
            )
        return turns

    def snapshot(self, session_id: str) -> list[dict[str, object]]:
        """Read-only snapshot of pending partials for one session.

        Used by the debug UI's Worker State panel to surface what's
        currently buffered per speaker. Does not mutate buffer state.

        Returns a list (one entry per `(session_id, speaker)` key
        currently buffered) with the keys:

          * `speaker` — the raw speaker label.
          * `speaker_role` — the latest `SpeakerRole` observed for
            this key.
          * `buffered_chars` / `buffered_words` — size of the
            accumulated text.
          * `start_ms` / `end_ms` — turn bounds (earliest partial
            start, latest partial end).
          * `text_preview` — first 60 chars of the accumulated text
            (useful for the UI; the full text is in `_accumulated_text`
            and is not exposed via the snapshot).
        """
        out: list[dict[str, object]] = []
        for (sid, speaker), text in self._accumulated_text.items():
            if sid != session_id:
                continue
            start, end = self._bounds.get((sid, speaker), (0, 0))
            role = self._roles.get((sid, speaker), SpeakerRole.OTHER)
            preview = text[:60] + ("…" if len(text) > 60 else "")
            out.append(
                {
                    "speaker": speaker,
                    "speaker_role": role.value,
                    "buffered_chars": len(text),
                    "buffered_words": len(text.split()),
                    "start_ms": start,
                    "end_ms": end,
                    "text_preview": preview,
                }
            )
        return out


__all__ = ["SpeakerTurn", "SpeakerTurnBuffer"]
