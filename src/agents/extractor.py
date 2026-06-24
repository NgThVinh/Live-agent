"""Gemini incremental-extraction agent.

Receives a short transcript snippet from the FormBuffer (via
`FormExtractionWorker`) and returns a structured
`ExtractionAgentOutput`. Used by the FormExtractionWorker.

The agent is a one-shot turn (no chat, no tools) — the same pattern as
`src.agents.copilot`. Tests monkey-patch `src.agents.build_extractor_agent`
so this never hits the network.
"""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic_ai import Agent

from src.agents.schemas import ExtractionAgentOutput
from src.config import settings
from src.logger import logger

# Mirror the copilot module — keep the Gemini key in the env so
# pydantic-ai's google provider can find it without extra wiring.
os.environ.setdefault("GEMINI_API_KEY", settings.gemini.API_KEY)


EXTRACTOR_INSTRUCTIONS = """\
You are a clinical extraction engine. You will receive short, real-time
snippets of a doctor-patient conversation. Do not summarize. Extract the
clinical entities from the snippet and map them to the corresponding
JSON schema keys:

  - chief_complaint
  - medical_history
  - symptoms
  - clinical_findings
  - diagnosis
  - lab_orders
  - prescriptions

Only output the JSON keys that are present in the snippet. If no
relevant clinical data is found, output an empty JSON object.

Prefer concise values. Use a string for single facts ("3 days"), a
list for multiple facts (["chest pain", "shortness of breath"]).
Do not invent data that isn't in the snippet.
"""


@lru_cache(maxsize=1)
def _build_extractor_agent() -> Agent[None, ExtractionAgentOutput]:
    if not settings.gemini.API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is empty. Set it in the environment or in a local .env file."
        )
    logger.info("Building Gemini extractor agent model={}", settings.gemini.model_string)
    return Agent(
        settings.gemini.model_string,
        output_type=ExtractionAgentOutput,
        instructions=EXTRACTOR_INSTRUCTIONS,
    )


def build_extractor_agent() -> Agent[None, ExtractionAgentOutput]:
    """Public accessor (test code can override the model)."""
    return _build_extractor_agent()