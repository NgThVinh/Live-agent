"""Mid-term summarization worker.

Triggered by `context.summarize.<session_id>` control messages. Reads the
short-term memory snapshot, calls the summarizer agent, and writes the
result back to memory.
"""

from __future__ import annotations

import asyncio

from src.config import settings
from src.logger import logger
from src.memory import MemoryStore
from src.memory.models import MidTermSummary
from src.pubsub import MessageBroker
from src.workers.base import Worker

# Import the module (not the symbol) so tests can patch the builder.
from src import agents as _agents_module


class SummarizationWorker(Worker):
    """One process-wide worker that fires on summarize-control messages."""

    def __init__(self, broker: MessageBroker, memory: MemoryStore) -> None:
        super().__init__(broker)
        self.memory = memory
        self.name = "summarizer"

    async def run(self) -> None:
        async with self.broker.subscribe("context.summarize.*") as sub:
            await self._mark_ready()
            while not self.is_stopping:
                try:
                    msg = await sub.get(timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                # Pull the session_id from the topic. The msg is a stub
                # segment envelope; we use it only as a trigger.
                topic = sub.topic_pattern  # the subscription's own pattern
                # Each delivery doesn't carry the source topic in the
                # message broker abstraction, so we accept a tiny amount
                # of redundancy and rely on the most recent trigger.
                # For the POC we recover the session_id from the
                # trigger's payload.
                if isinstance(msg, dict):
                    session_id = msg.get("session_id", "unknown")
                else:
                    session_id = getattr(msg, "session_id", "unknown")
                await self._summarize(session_id)

    async def _summarize(self, session_id: str) -> None:
        snap = await self.memory.snapshot(session_id, long_term_top_k=0)
        if not snap.short_term:
            return
        logger.info("Summarizing session={} n_turns={}", session_id, len(snap.short_term))
        transcript = "\n".join(
            f"[{t.speaker}] {t.text}" for t in snap.short_term
        )
        try:
            agent = _agents_module.build_summarizer_agent()
            result = await agent.run(transcript)
            output = result.output
            summary = MidTermSummary(
                session_id=session_id,
                text=output.summary,
                covers_until_ms=snap.short_term[-1].end_ms,
            )
            await self.memory.write_summary(summary)
            # Mark only on success — clears the in-flight claim and
            # bumps the watermark so the next batch waits another N
            # turns. If Gemini 5xx's, we release the claim so the
            # next final segment can re-trigger (without this, the
            # cost-amplification bug fires on every turn).
            await self.memory.mark_summarized(session_id)
            # Instrument: emit a per-summary counter + the latest
            # covered time so the dashboard can show the watermark.
            self.record_activity(
                "summaries_emitted",
                last_summary_chars=len(summary.text),
                last_covers_until_ms=summary.covers_until_ms,
            )
        except Exception:
            logger.exception("Summarization failed for session={}", session_id)
            await self.memory.release_summarize(session_id)
