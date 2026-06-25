"""Re-exports for the agents package."""

from src.agents.copilot import build_copilot_agent
from src.agents.extractor import build_extractor_agent
from src.agents.form_registry import FORM_REGISTRY, FormSpec, resolve_legacy_form_spec
from src.agents.schemas import (
    CopilotAgentOutput,
    OutpatientExamExtraction,  # new canonical name
    ExtractionAgentOutput,     # alias kept for back-compat
    SummaryAgentOutput,
)
from src.agents.summarizer import build_summarizer_agent

__all__ = [
    "FORM_REGISTRY",
    "FormSpec",
    "resolve_legacy_form_spec",
    "CopilotAgentOutput",
    "OutpatientExamExtraction",
    "ExtractionAgentOutput",
    "SummaryAgentOutput",
    "build_copilot_agent",
    "build_extractor_agent",
    "build_summarizer_agent",
]