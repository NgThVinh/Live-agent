"""Aggregated config — `from src.config import settings`.

We don't use pydantic-settings' built-in `.env` loader because it
applies the same env file to every settings group, which causes
"extra fields" validation errors when the prefix doesn't match. Instead
we load `.env` once into the process env at module import time, and
let each group pick up its prefixed vars the normal way.
"""

from pathlib import Path

from src.config.app import AppSettings
from src.config.deepgram import DeepgramSettings
from src.config.gemini import GeminiSettings
from src.config.livekit import LiveKitSettings
from src.config.log import LogSettings
from src.config.pubsub import PubSubSettings
from src.config.scribe import (
    FormExtractionSettings,
    MemorySettings,
    PersistentSettings,
    YBridgeSettings,
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"

if _ENV_FILE.exists():
    from dotenv import load_dotenv

    load_dotenv(_ENV_FILE, override=False)


class Settings:
    """Aggregates all config groups into a single access point."""

    def __init__(self) -> None:
        self.app = AppSettings()
        self.log = LogSettings()
        self.gemini = GeminiSettings()
        self.pubsub = PubSubSettings()
        self.memory = MemorySettings()
        self.form_extraction = FormExtractionSettings()
        self.persistent = PersistentSettings()
        self.y_bridge = YBridgeSettings()
        self.livekit = LiveKitSettings()
        self.deepgram = DeepgramSettings()


settings = Settings()
