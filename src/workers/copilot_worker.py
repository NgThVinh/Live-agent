"""Gemini copilot worker.

Subscribes to `transcript.*` and, on every final segment, calls the
copilot agent to produce a structured insight. Publishes to
`insight.<session_id>`.

This is the highest-latency worker in the pipeline. It must be cheap to
backpressure on: we never want a slow LLM to block the STT feed.
"""

from __future__ import annotations

import asyncio
from typing import cast

from pydantic_ai import Agent

from src.agents.schemas import CopilotAgentOutput
from src.logger import logger
from src.memory import MemoryStore
from src.pubsub import MessageBroker, topic_insight, topic_transcript, topic_wildcard
from src.schemas.insights import CopilotInsight, InsightSource
from src.schemas.transcript import TranscriptSegment
from src.workers.base import Worker

# We import the module (not the symbol) so test code can monkey-patch
# `src.agents.build_copilot_agent` at runtime.
from src import agents as _agents_module


def _build_prompt(snapshot, seg: TranscriptSegment) -> str:
    """Render the memory snapshot + new segment as a single user message.

    The role of the speaker is the primary signal: when the patient
    speaks, the copilot should suggest questions / action items for the
    practitioner. When the practitioner speaks, the copilot should
    surface supporting info or verify the decision.
    """
    lines: list[str] = []
    role = seg.speaker_role.value
    lines.append(f"New turn (speaker={seg.speaker}, role={role}): {seg.text!r}")
    lines.append(
        f"The {role} just spoke. "
        + (
            "Generate a 'suggested_question' for the practitioner or an 'action_item' (lab, exam, follow-up)."
            if role == "patient"
            else "Generate a 'suggested_response' that gives the practitioner supporting info, or a 'summary'."
            if role == "practitioner"
            else "Generate a 'summary' insight with any context that may matter."
        )
    )
    if snapshot.mid_term:
        lines.append("\nMid-term summaries so far:")
        for s in snapshot.mid_term[-3:]:
            lines.append(f"- {s.text}")
    if snapshot.short_term:
        lines.append("\nRecent short-term turns (with role):")
        for t in snapshot.short_term[-5:]:
            lines.append(f"  [{t.speaker_role.value}/{t.speaker}] {t.text}")
    if snapshot.long_term:
        lines.append("\nRelevant long-term facts:")
        for f in snapshot.long_term:
            lines.append(f"- {f.title}: {f.body}")
    return "\n".join(lines)


class CopilotWorker(Worker):
    """One worker process-wide. Handles all sessions."""

    def __init__(self, broker: MessageBroker, memory: MemoryStore) -> None:
        super().__init__(broker)
        self.memory = memory
        self.name = "copilot"

    async def run(self) -> None:
        async with self.broker.subscribe(topic_wildcard("transcript.")) as sub:
            await self._mark_ready()
            while not self.is_stopping:
                try:
                    msg = await sub.get(timeout=0.5)
                except asyncio.TimeoutError:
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
                # published turn and starve the copilot.
                await self._handle(seg)

    async def _handle(self, seg: TranscriptSegment) -> None:
        snapshot = await self.memory.snapshot(seg.session_id)
        prompt = _build_prompt(snapshot, seg)
        logger.debug("Copilot prompt session={} chars={}", seg.session_id, len(prompt))
        try:
            agent = cast(Agent, _agents_module.build_copilot_agent())
            result = await agent.run(prompt, deps=snapshot)
            if result is None:
                logger.error("Copilot agent returned None for session={}", seg.session_id)
                return
            out: CopilotAgentOutput = result.output
            if out is None:
                logger.error("Copilot agent returned output=None for session={}", seg.session_id)
                return
            insight = CopilotInsight(
                session_id=seg.session_id,
                type=out.type,
                urgency=out.urgency,
                title=out.title,
                body=out.body,
                rationale=out.rationale,
                source=InsightSource(
                    session_id=seg.session_id,
                    speaker=seg.speaker,
                    speaker_role=seg.speaker_role,
                    start_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                ),
            )
            await self.broker.publish(topic_insight(seg.session_id), insight)
            logger.info(
                "Insight session={} role={} type={} urgency={} title={!r}",
                seg.session_id,
                seg.speaker_role.value,
                insight.type.value,
                insight.urgency.value,
                insight.title,
            )
            # Instrument: refresh `last_urgency` so the dashboard can
            # show the most recent copilot output's urgency without
            # re-fetching /api/v1/sessions/<sid>/insights.
            self.record_activity(
                "insights_emitted",
                last_urgency=insight.urgency.value,
                last_insight_type=insight.type.value,
            )
        except Exception as e:
            logger.exception("Copilot call failed for session={}: {!r}", seg.session_id, e)
