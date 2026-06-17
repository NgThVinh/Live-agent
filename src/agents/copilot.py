"""Gemini-powered copilot agent.

Wraps a PydanticAI `Agent` that turns a memory snapshot + the most recent
transcript segment into a structured `CopilotInsight`. Used by the
copilot worker.

PydanticAI agent: `google-gla:<model>` — see `GeminiSettings.model_string`.

The agent is intentionally *not* a chat agent. It's a one-shot turn:
give it a snapshot, get a JSON-shaped insight back. No tool calls in
the POC — tools are added when we wire in RAG.
"""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic_ai import Agent

from src.agents.schemas import CopilotAgentOutput
from src.config import settings
from src.logger import logger
from src.memory.models import MemorySnapshot

# Keep Gemini key in the env so pydantic-ai's google-gla provider can find it.
os.environ.setdefault("GEMINI_API_KEY", settings.gemini.API_KEY)


COPILOT_INSTRUCTIONS = """\
You are a clinical decision-support copilot. You listen passively to a
doctor-patient visit and emit ONE concise, actionable insight per turn.

Audience: the physician (not the patient). Tone: professional, brief,
non-alarmist. Never invent information that isn't in the transcript or
memory. If the conversation doesn't warrant an insight right now, return
a `summary` insight with urgency=info and an empty body.

You receive a structured memory snapshot (short-term recent turns +
rolling mid-term summaries + a few long-term protocol facts) and the
newest final transcript segment. Respond with structured JSON:

  - type:        one of: summary, suggested_question, suggested_response,
                 sentiment_alert, action_item, coding_hint
  - urgency:     info | normal | high
  - title:       ≤ 120 chars, headline
  - body:        ≤ 3 sentences
  - rationale:   1 sentence grounding the insight in the transcript

Prefer the most clinically actionable insight. Use the long-term facts
when they directly apply (e.g. mention "HEART score" if chest pain
workup is being planned). Do not hallucinate labs or vitals that
weren't stated.
"""


@lru_cache(maxsize=1)
def _build_copilot_agent() -> Agent[MemorySnapshot, CopilotAgentOutput]:
    """Construct the agent once and reuse it. PydanticAI agents are stateless."""
    if not settings.gemini.API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is empty. Set it in the environment or in a local .env file."
        )
    logger.info("Building Gemini copilot agent model={}", settings.gemini.model_string)
    return Agent(
        settings.gemini.model_string,
        output_type=CopilotAgentOutput,
        instructions=COPILOT_INSTRUCTIONS,
    )


def build_copilot_agent() -> Agent[MemorySnapshot, CopilotAgentOutput]:
    """Public accessor (test code can override the model)."""
    return _build_copilot_agent()
