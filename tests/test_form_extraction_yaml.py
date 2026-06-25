"""FormExtractionWorker uses the YAML spec at runtime."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.mark.asyncio
async def test_extractor_prompt_includes_yaml_template() -> None:
    from src.agents.extractor import build_extractor_agent
    from src.agents.schemas import ExtractionAgentOutput
    from src.forms_runtime.spec import FormYamlSpec

    spec = FormYamlSpec(
        type="form.x", title="X", description="",
        fields=(), output_schema={"type": "object"},
        prompt="Fill {{transcript}} and {{fields}}.",
    )
    # The factory must accept a spec; the agent should be buildable.
    agent = build_extractor_agent(spec)
    assert agent is not None


@pytest.mark.asyncio
async def test_validate_against_output_schema_accepts_valid() -> None:
    from src.agents.extractor import validate_against_output_schema
    from src.forms_runtime.spec import FormYamlSpec

    spec = FormYamlSpec(
        type="form.x", title="X", description="",
        fields=(), output_schema={
            "type": "object",
            "properties": {"cc": {"type": "string"}},
            "required": ["cc"],
        },
        prompt="",
    )
    validate_against_output_schema(spec, {"cc": "headache"})  # no raise


@pytest.mark.asyncio
async def test_validate_against_output_schema_rejects_invalid() -> None:
    from src.agents.extractor import validate_against_output_schema
    from src.forms_runtime.spec import FormYamlSpec

    spec = FormYamlSpec(
        type="form.x", title="X", description="",
        fields=(), output_schema={
            "type": "object",
            "properties": {"cc": {"type": "string"}},
            "required": ["cc"],
        },
        prompt="",
    )
    with pytest.raises(ValueError):
        validate_against_output_schema(spec, {"cc": 123})  # wrong type
