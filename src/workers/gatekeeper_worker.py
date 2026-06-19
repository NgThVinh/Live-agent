"""Semantic Gatekeeper worker.

Subscribes to every `transcript.*` topic. For each `kind="final"`
segment it decides whether to:

  * hold it in the per-session buffer (utterance is short, no clinical
    signal yet), or
  * release the buffer plus the new segment to `trigger_llm_extraction.*`
    as a single `GatekeeperRelease` payload.

The decision is purely local (no LLM call) so the gatekeeper never
incurs API cost on filler utterances. It is the cheap pre-filter
sitting between the STT pipeline and the Gemini extractor.

Config (from `GatekeeperSettings`):
  * `MIN_WORDS`     — segment must be ≥ this many words to flush on its own.
  * `MAX_BUFFER_MS` — soft cap: force a flush if the held buffer is older
                      than this, even without a clinical keyword.
  * `KEYWORDS`      — comma-separated substring list (case-insensitive).
                      If the segment text contains any keyword the buffer
                      is flushed.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from src.config.scribe import GatekeeperSettings
from src.logger import logger
from src.pubsub import MessageBroker, topic_trigger_llm, topic_wildcard
from src.schemas.gatekeeper import GatekeeperRelease
from src.schemas.transcript import TranscriptSegment
from src.workers.base import Worker


@dataclass
class _Buffer:
    """Per-session held transcript segments."""

    segments: list[TranscriptSegment] = field(default_factory=list)
    text: str = ""
    started_at_ms: int = 0

    def append(self, seg: TranscriptSegment) -> None:
        if not self.segments:
            self.started_at_ms = int(time.time() * 1000)
        self.segments.append(seg)
        if self.text:
            self.text = self.text.rstrip() + " " + seg.text.strip()
        else:
            self.text = seg.text.strip()

    def clear(self) -> None:
        self.segments.clear()
        self.text = ""
        self.started_at_ms = 0

    def age_ms(self) -> int:
        if self.started_at_ms == 0:
            return 0
        return int(time.time() * 1000) - self.started_at_ms


class GatekeeperWorker(Worker):
    """Process-wide worker. One per app instance; keyed by session id internally."""

    def __init__(self, broker: MessageBroker, settings: GatekeeperSettings) -> None:
        super().__init__(broker)
        self._settings = settings
        self._keywords = [kw.strip().lower() for kw in settings.KEYWORDS.split(",") if kw.strip()]
        self._buffers: dict[str, _Buffer] = {}
        self.name = "gatekeeper"

    async def run(self) -> None:
        async with self.broker.subscribe(topic_wildcard("transcript.")) as sub:
            await self._mark_ready()
            while not self.is_stopping:
                try:
                    msg = await sub.get(timeout=0.5)
                except asyncio.TimeoutError:
                    # Periodically enforce MAX_BUFFER_MS so a stuck
                    # session still flushes eventually.
                    await self._flush_stale()
                    continue

                seg = (
                    TranscriptSegment.model_validate(msg)
                    if isinstance(msg, dict)
                    else msg
                )
                # Broker contract: every published segment on
                # `transcript.*` is a final stitched turn — the STT
                # worker's `SpeakerTurnBuffer` emits one segment per
                # speaker window with `kind` left unset. Filtering on
                # `kind == "final"` here would silently drop every
                # published turn and starve the gatekeeper.
                await self._on_final(seg)

    async def _on_final(self, seg: TranscriptSegment) -> None:
        buf = self._buffers.setdefault(seg.session_id, _Buffer())
        text = seg.text.strip()
        word_count = len(text.split())
        hits_keyword = self._matches_keyword(text)
        long_enough = word_count >= self._settings.MIN_WORDS

        if (long_enough or hits_keyword) and (buf.segments or text):
            # Flush: include everything in the buffer + this segment.
            buf.append(seg)
            await self._flush(seg.session_id)
            # Instrument: a final arrived that triggered (or forced)
            # an immediate release.
            self.record_activity(
                "finals_received",
                pending_sessions=self._pending_snapshot(),
            )
            return

        buf.append(seg)
        # Instrument: a final arrived that did NOT release (held in
        # buffer). Useful for the dashboard to see "gatekeeper is
        # holding N sessions waiting for more signal".
        self.record_activity(
            "finals_received",
            pending_sessions=self._pending_snapshot(),
        )

    async def _flush_stale(self) -> None:
        now = self._buffers.copy()
        for sid, buf in now.items():
            if buf.segments and buf.age_ms() >= self._settings.MAX_BUFFER_MS:
                await self._flush(sid)

    async def _flush(self, session_id: str) -> None:
        buf = self._buffers.get(session_id)
        if not buf or not buf.segments:
            return
        release = GatekeeperRelease(
            session_id=session_id,
            text=buf.text,
            released_segments=list(buf.segments),
        )
        await self.broker.publish(topic_trigger_llm(session_id), release)
        logger.debug(
            "Gatekeeper released session={} segments={} chars={}",
            session_id,
            len(buf.segments),
            len(buf.text),
        )
        buf.clear()
        # Instrument: a release just hit the broker. Refresh the
        # pending-sessions snapshot for the Worker State panel.
        self.record_activity(
            "releases_emitted",
            pending_sessions=self._pending_snapshot(),
        )

    def _pending_snapshot(self) -> list[dict[str, object]]:
        """Read-only snapshot of per-session pending buffers."""
        return [
            {
                "session_id": sid,
                "segment_count": len(buf.segments),
                "chars": len(buf.text),
                "age_ms": buf.age_ms(),
            }
            for sid, buf in self._buffers.items()
            if buf.segments
        ]

    def _matches_keyword(self, text: str) -> bool:
        lowered = text.lower()
        return any(kw in lowered for kw in self._keywords)