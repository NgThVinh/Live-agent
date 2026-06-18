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
                if seg.kind != "final":
                    continue
                await self.memory.append_transcript(seg)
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
