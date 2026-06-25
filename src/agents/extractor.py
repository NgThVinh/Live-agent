"""Gemini incremental-extraction agent.

Receives a short transcript snippet from the FormBuffer (via
`FormExtractionWorker`) and returns a structured extraction payload.

There are two construction paths here, mirroring two distinct modes
the worker supports:

  1. **YAML-driven (preferred).** `build_extractor_agent(spec)` builds
     a `pydantic-ai` Agent whose `system_prompt` is the form's
     `spec.prompt` and whose output type is `dict`. The worker then
     validates the returned dict against `spec.output_schema` (JSON
     Schema) via `validate_against_output_schema`.

  2. **Legacy hard-coded.** `_build_extractor_agent()` (and the
     legacy `_form_registry_legacy.build_outpatient_exam_agent`) build
     an `Agent[None, OutpatientExamExtraction]` for the outpatient
     exam form. Tests that don't wire a YAML spec resolver still hit
     this path; it's kept here as a back-compat fallback until Task 8
     deprecates the legacy module.

Tests monkey-patch `src.agents.build_extractor_agent` so the YAML
path never hits the network.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import TYPE_CHECKING

from pydantic_ai import Agent

from src.agents.schemas import ExtractionAgentOutput
from src.config import settings
from src.logger import logger

if TYPE_CHECKING:
    from src.forms_runtime.spec import FormYamlSpec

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


# --- legacy hard-coded agent (kept for the outpatient_exam fallback) ---


@lru_cache(maxsize=1)
def _build_extractor_agent() -> Agent[None, ExtractionAgentOutput]:
    """Build the legacy outpatient-exam extractor. Used by the worker
    when no YAML spec resolver is wired (back-compat for tests).
    """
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


# --- YAML-driven agent ---


def build_extractor_agent(
    spec: "FormYamlSpec",
    *,
    model: str | None = None,
) -> Agent[None, dict]:
    """Build a pydantic-ai Agent that returns a dict matching `spec.output_schema`.

    The agent's prompt is `spec.prompt` (used as the system prompt).
    The agent returns `dict`; we validate against the JSON Schema in
    `spec.output_schema` via `validate_against_output_schema` after each
    call.
    """
    return Agent(
        model or settings.gemini.model_string,
        output_type=dict,
        system_prompt=spec.prompt,
    )


def validate_against_output_schema(spec: "FormYamlSpec", data: dict) -> None:
    """Validate a dict against the form's `output_schema`. Raises
    `ValueError` on failure (wrapping the underlying jsonschema
    `ValidationError` so callers can catch a single, standard exception).
    """
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import ValidationError as _JSONSchemaError

    validator = Draft202012Validator(spec.output_schema)
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    if not errors:
        return
    # Surface the first error in a stable, message-only form so callers
    # (and tests) don't need to import jsonschema's exception types.
    raise ValueError(f"output_schema validation failed: {errors[0].message}")
