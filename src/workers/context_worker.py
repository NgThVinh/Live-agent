"""Context manager worker.

Subscribes to `transcript.*` (all sessions), updates short-term memory,
and emits a control message on the special `context.summarize.<session_id>`
topic when a session is due for summarization.
"""

from __future__ import annotations

import asyncio

from src.logger import logger
from src.memory import MemoryStore
from src.pubsub import MessageBroker, topic_transcript, topic_wildcard
from src.schemas.transcript import TranscriptSegment
from src.workers.base import Worker


class ContextWorker(Worker):
    """One process-wide worker that handles every session."""

    def __init__(self, broker: MessageBroker, memory: MemoryStore) -> None:
        super().__init__(broker)
        self.memory = memory
        self.name = "context"

    async def run(self) -> None:
        async with self.broker.subscribe(topic_wildcard("transcript.")) as sub:
            await self._mark_ready()
            while not self.is_stopping:
                try:
                    msg = await sub.get(timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if isinstance(msg, dict):
                    seg = TranscriptSegment.model_validate(msg)
                else:
                    seg = msg
                # Broker contract: every published segment on
                # `transcript.*` is a final stitched turn (the STT
                # worker's `SpeakerTurnBuffer` emits one segment per
                # speaker window with `kind` left unset). We do NOT
                # filter on `kind == "final"` here — that would
                # silently drop every published turn and starve the
                # downstream pipeline.
                await self.memory.append_transcript(seg)
                self.record_activity("turns_appended")
                if self.memory.should_summarize(seg.session_id):
                    # Atomically claim the trigger so a slow/failed
                    # Gemini call does not cause us to re-fire on
                    # every subsequent turn (cost amplification). The
                    # flag is released by the summarization worker on
                    # success (`mark_summarized`) or failure
                    # (`release_summarize`).
                    if await self.memory.try_claim_summarize(seg.session_id):
                        await self.broker.publish(
                            f"context.summarize.{seg.session_id}",
                            seg,
                        )
                        logger.debug(
                            "Triggered summarization for session={}", seg.session_id
                        )
                        # Instrument: distinguish summarize-triggers
                        # from regular turns so the dashboard can
                        # surface "context triggered a summarize".
                        self.record_activity("summarize_triggers")
