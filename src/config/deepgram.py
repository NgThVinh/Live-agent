"""Deepgram STT configuration — for the livekit-plugins-deepgram plugin.

`nova-3` is the default — better speaker diarization than `-medical`, which
optimises for medical vocabulary (WER) rather than speaker separation.
Set `DEEPGRAM_MODEL=nova-3-medical` in `.env` if you need the medical vocab
boost and don't need sharp diarization.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class DeepgramSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DEEPGRAM_", extra="ignore")

    API_KEY: str = ""

    MODEL: str = "nova-3"
    """One of: nova-3, nova-3-medical, nova-2, ... (see Deepgram docs)."""

    LANGUAGE: str = "en"

    PRIMARY_SPEAKER_DETECTION: bool = True
    """Wrap the STT with MultiSpeakerAdapter. The primary speaker is the
    patient by default; the other speaker is the practitioner."""

    INTERIM_DIARIZATION: bool = True
    """Extract `speaker_id` from interim transcripts, not just finals.

    The upstream `livekit-plugins-deepgram` deliberately strips speaker info
    from interim results (stt.py:776-780) because the word-level tags are
    less stable than finals. For live diarization in the clinical UI we want
    role tags as soon as possible, so we run Deepgram inside a thin STT
    subclass that re-extracts the dominant speaker on interim too. The
    downstream `MultiSpeakerAdapter.on_stt_event()` then sets `is_primary_speaker`
    on interim events as well, which lets the role resolver resolve roles
    mid-utterance instead of waiting for an endpoint.
    """

    USE_VAD: bool = False
    """Off by default — Deepgram's native END_OF_SPEECH events are sufficient
    for clinical use. If you need sub-segment control (e.g. to inject
    INTERIM_TRANSCRIPTs into the live UI), set this to True and wire Silero VAD
    via the factory."""
