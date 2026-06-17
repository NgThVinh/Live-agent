"""Mid-term memory summarizer agent.

Takes a window of short-term turns and condenses them into a single
`MidTermSummary`. Uses a smaller Gemini call (flash) — summarization is
the hot path for context compression.
"""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic_ai import Agent

from src.agents.schemas import SummaryAgentOutput
from src.config import settings
from src.logger import logger
from src.memory.models import ShortTermTurn

os.environ.setdefault("GEMINI_API_KEY", settings.gemini.API_KEY)


SUMMARIZER_INSTRUCTIONS = """\
You compress a rolling window of doctor-patient dialogue into a tight
summary. The output is later fed back into the copilot's context, so
preserve all clinically relevant facts (medications, doses, family
history, plans, vitals) and drop greetings, filler, and small talk.

Respond with structured JSON:
  - summary:    ≤ 6 sentences capturing the arc of the visit
  - key_facts:  short atomic facts worth keeping verbatim
"""


@lru_cache(maxsize=1)
def _build_summarizer_agent() -> Agent[list[ShortTermTurn], SummaryAgentOutput]:
    if not settings.gemini.API_KEY:
        raise RuntimeError("GEMINI_API_KEY is empty.")
    logger.info("Building Gemini summarizer agent model={}", settings.gemini.model_string)
    return Agent(
        settings.gemini.model_string,
        output_type=SummaryAgentOutput,
        instructions=SUMMARIZER_INSTRUCTIONS,
    )


def build_summarizer_agent() -> Agent[list[ShortTermTurn], SummaryAgentOutput]:
    return _build_summarizer_agent()
