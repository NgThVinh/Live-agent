"""LLM Extraction worker.

Subscribes to every `trigger_llm_extraction.*` topic (the Gatekeeper's
output). For each `GatekeeperRelease`, calls the Gemini extractor agent
on the concatenated text and publishes a `FormUpdate` payload to
`form_update.<session_id>`.

Like the Copilot worker, this never blocks the STT pipeline: it does
not hold the broker while the LLM thinks, and a slow LLM does not
back-pressure transcript delivery.

The agent is constructed lazily (`build_extractor_agent()`) so tests
can monkey-patch `src.agents.build_extractor_agent` exactly the same
way they patch `build_copilot_agent`.
"""

from __future__ import annotations

import asyncio
from typing import cast

from pydantic_ai import Agent

from src.agents.schemas import ExtractionAgentOutput
from src.logger import logger
from src.pubsub import MessageBroker, topic_form_update, topic_wildcard
from src.schemas.form_update import FormUpdate
from src.schemas.gatekeeper import GatekeeperRelease
from src.workers.base import Worker

# Import the module, not the symbol, so test code can monkey-patch
# `src.agents.build_extractor_agent`.
from src import agents as _agents_module


class ExtractionWorker(Worker):
    """Process-wide worker. Handles every session via wildcard subscription."""

    def __init__(self, broker: MessageBroker) -> None:
        super().__init__(broker)
        self.name = "extractor"

    async def run(self) -> None:
        async with self.broker.subscribe(topic_wildcard("trigger_llm_extraction.")) as sub:
            await self._mark_ready()
            while not self.is_stopping:
                try:
                    msg = await sub.get(timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                release = (
                    GatekeeperRelease.model_validate(msg)
                    if isinstance(msg, dict)
                    else msg
                )
                await self._handle(release)

    async def _handle(self, release: GatekeeperRelease) -> None:
        try:
            agent = cast(Agent, _agents_module.build_extractor_agent())
            result = await agent.run(release.text)
            if result is None:
                logger.error("Extractor agent returned None for session={}", release.session_id)
                return
            out: ExtractionAgentOutput = result.output
            if out is None:
                logger.error("Extractor agent returned output=None for session={}", release.session_id)
                return

            non_empty = out.non_empty()
            if not non_empty:
                logger.debug(
                    "Extractor produced empty payload for session={}", release.session_id
                )
                return

            update = FormUpdate(
                session_id=release.session_id,
                fields=non_empty,
                source_text=release.text,
            )
            await self.broker.publish(topic_form_update(release.session_id), update)
            logger.info(
                "FormUpdate session={} keys={}",
                release.session_id,
                sorted(non_empty.keys()),
            )
            # Instrument: track per-update field list so the dashboard
            # can show "what fields did the extractor just touch".
            self.record_activity(
                "form_updates_emitted",
                last_fields=sorted(non_empty.keys()),
            )
        except Exception as e:
            logger.exception("Extractor call failed for session={}: {!r}", release.session_id, e)