"""End-to-end test of the pipeline using the in-process broker and a
fake agent (no real LLM). Verifies that:

  1. Audio chunks → STT → transcript topic
  2. Transcripts → memory + copilot (with a fake agent) → insight topic
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import cast

import pytest

from src.agents.schemas import CopilotAgentOutput
from src.config.scribe import GatekeeperSettings
from src.diarization import MockRoleMapper
from src.memory import MemoryStore
from src.pubsub import MemoryBroker, topic_audio, topic_insight, topic_transcript
from src.schemas.audio import AudioChunk
from src.schemas.insights import CopilotInsight, InsightType
from src.schemas.transcript import TranscriptSegment
from src.transcription import MockSttService
from src.workers import ContextWorker, CopilotWorker, ExtractionWorker, GatekeeperWorker, SttWorker


class FakeCopilotAgent:
    """Drop-in replacement for the PydanticAI agent. Avoids network."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def run(self, prompt, deps=None):  # type: ignore[no-untyped-def]
        self.calls.append(prompt)
        output = CopilotAgentOutput(
            type=InsightType.SUMMARY,
            title="test insight",
            body="synthetic body",
            rationale="synthetic rationale",
        )

        class _R:
            def __init__(self, o: CopilotAgentOutput) -> None:
                self.output = o

        return _R(output)


async def _chunks(turns: int, chunks_per_turn: int = 2) -> AsyncIterator[AudioChunk]:
    for i in range(turns):
        for j in range(chunks_per_turn):
            yield AudioChunk(
                session_id="s1",
                speaker="agent" if i % 2 == 0 else "patient",
                seq=i * chunks_per_turn + j,
                audio_b64="AAAA",
                is_final=(j == chunks_per_turn - 1),
            )


@pytest.mark.asyncio
async def test_audio_to_insight_round_trip(monkeypatch):
    broker = MemoryBroker()
    memory = MemoryStore(summarize_every_n_turns=100)  # disable summarization
    stt = MockSttService(chunk_duration_ms=1, emit_partials=False)
    await broker.start()

    # Patch the agent builder at its source — the copilot worker does
    # `from src.agents import build_copilot_agent`, so we must patch the
    # name on the `src.agents` module (the worker reads it back via
    # `src.agents.build_copilot_agent()` at call time, see copilot.py).
    from src import agents as agents_module

    fake = FakeCopilotAgent()
    monkeypatch.setattr(agents_module, "build_copilot_agent", lambda: fake)

    try:
        stt_worker = SttWorker(broker, stt, MockRoleMapper(), "s1")
        ctx_worker = ContextWorker(broker, memory)
        copilot = CopilotWorker(broker, memory)

        # Egress subscription — we listen for insights
        stt_worker.start()
        ctx_worker.start()
        copilot.start()
        # Wait for workers to subscribe before publishing, otherwise the
        # first message on each topic is lost.
        await stt_worker.wait_ready()
        await ctx_worker.wait_ready()
        await copilot.wait_ready()

        async with broker.subscribe(topic_insight("s1")) as sub:
            # Publish a steady stream of audio chunks
            async def feed() -> None:
                async for chunk in _chunks(turns=3, chunks_per_turn=2):
                    await broker.publish(topic_audio("s1"), chunk)

            feed_task = asyncio.create_task(feed())

            insights: list[CopilotInsight] = []
            for _ in range(3):
                msg = await asyncio.wait_for(sub.get(), timeout=5.0)
                insight = (
                    CopilotInsight.model_validate(msg)
                    if isinstance(msg, dict)
                    else msg
                )
                insights.append(insight)

            await feed_task

        # Verify: 3 final segments produced 3 insights (one per turn)
        assert len(insights) == 3
        assert all(i.type == InsightType.SUMMARY for i in insights)
        # And memory was updated
        snap = await memory.snapshot("s1")
        assert len(snap.short_term) == 3
        # The fake agent was called for every turn
        assert len(fake.calls) == 3
    finally:
        for w in (stt_worker, ctx_worker, copilot):
            await w.stop()
        await broker.stop()


@pytest.mark.asyncio
async def test_context_worker_triggers_summarization(monkeypatch):
    """When short-term memory hits the threshold, the context worker should
    publish a `context.summarize.*` control message."""

    broker = MemoryBroker()
    memory = MemoryStore(summarize_every_n_turns=2)
    await broker.start()

    ctx = ContextWorker(broker, memory)
    ctx.start()
    await ctx.wait_ready()
    try:
        async with broker.subscribe("context.summarize.*") as sub:
            # Threshold is 2. Publish 2 turns, expect 1 trigger, simulate
            # summarization completion, publish 2 more, expect another.
            # The single-flight claim prevents re-fire while a Gemini
            # call is in flight, so we must release it between batches.
            for batch_idx in range(2):
                for t in range(2):
                    t_idx = batch_idx * 2 + t
                    seg = TranscriptSegment(
                        session_id="s1",
                        speaker="patient",
                        kind="final",
                        text=f"turn {t_idx}",
                        start_ms=t_idx * 100,
                        end_ms=(t_idx + 1) * 100,
                    )
                    await broker.publish(topic_transcript("s1"), seg)
                # The worker fires the trigger once it sees the 2nd turn.
                msg = await asyncio.wait_for(sub.get(), timeout=2.0)
                assert msg.session_id == "s1"
                # Simulate the summarization worker completing the call.
                # This releases the single-flight claim so the next batch
                # can fire its own trigger.
                await memory.mark_summarized("s1")
            # While a trigger is in flight, no further triggers fire even
            # if more turns pile up — verify by publishing 2 more and
            # asserting the trigger does NOT appear.
            await memory.try_claim_summarize("s1")
            for t in range(2):
                t_idx = 4 + t
                seg = TranscriptSegment(
                    session_id="s1",
                    speaker="patient",
                    kind="final",
                    text=f"turn {t_idx}",
                    start_ms=t_idx * 100,
                    end_ms=(t_idx + 1) * 100,
                )
                await broker.publish(topic_transcript("s1"), seg)
            await asyncio.sleep(0.2)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(sub.get(), timeout=0.3)
    finally:
        await ctx.stop()
        await broker.stop()
