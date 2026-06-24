"""LiveKit Cloud configuration — for joining rooms and minting tokens."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class LiveKitSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LIVEKIT_", extra="ignore")

    URL: str = "wss://your-project.livekit.cloud"
    """LiveKit Cloud WebSocket URL (e.g. wss://your-project.livekit.cloud)."""

    API_KEY: str = ""
    """LiveKit Cloud project API key. Used to mint access tokens."""

    API_SECRET: str = ""
    """LiveKit Cloud project API secret. Used to mint access tokens."""
