"""Gemini LLM configuration. Consumed by the PydanticAI agent."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class GeminiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GEMINI_")

    API_KEY: str = ""
    MODEL: str = "gemini-1.5-flash"

    @property
    def model_string(self) -> str:
        """PydanticAI uses the `google:<model>` prefix for Gemini (GLA is deprecated)."""
        return f"google:{self.MODEL}"
