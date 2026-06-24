"""Deepgram STT configuration — for the livekit-plugins-deepgram plugin.

Deepgram Nova-3 is the default model. Nova-3-Medical is the clinical-specialized
variant and ships with improved accuracy on medical vocabulary; it is the
default for this clinical POC.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class DeepgramSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DEEPGRAM_", extra="ignore")

    API_KEY: str = ""

    MODEL: str = "nova-3-medical"
    """One of: nova-3, nova-3-medical, nova-2, ... (see Deepgram docs)."""

    LANGUAGE: str = "en"

    PRIMARY_SPEAKER_DETECTION: bool = True
    """Wrap the STT with MultiSpeakerAdapter. The primary speaker is the
    patient by default; the other speaker is the practitioner."""

    USE_VAD: bool = False
    """Off by default — Deepgram's native END_OF_SPEECH events are sufficient
    for clinical use. If you need sub-segment control (e.g. to inject
    INTERIM_TRANSCRIPTs into the live UI), set this to True and wire Silero VAD
    via the factory."""
