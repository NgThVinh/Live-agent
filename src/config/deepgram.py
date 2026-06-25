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

    DIARIZATION: bool = True
    """Turn Deepgram's speaker diarization on/off at the API level.

    When False, Deepgram does not return `speaker_id` on any transcript
    (final or interim). This means:

    - `PRIMARY_SPEAKER_DETECTION` becomes a no-op — `MultiSpeakerAdapter`
      needs speaker tags to pick the primary speaker, so the factory
      skips the wrapper when DIARIZATION is off (every segment is
      treated as a single, untagged speaker).
    - `INTERIM_DIARIZATION` is meaningless — there is nothing to retain
      on interim transcripts if Deepgram never emitted it on finals.
      The factory still respects the setting (it picks
      `DeepgramInterimSTT`), but the segment will carry no speaker info.

    Disable this when running Deepgram against a single-speaker audio
    source (e.g. a dictation-only workflow) or when the latency cost of
    diarization is unwanted. Keep it on for the canonical two-speaker
    doctor-patient encounter.
    """

    PRIMARY_SPEAKER_DETECTION: bool = True
    """Wrap the STT with MultiSpeakerAdapter. The primary speaker is the
    patient by default; the other speaker is the practitioner. Requires
    `DIARIZATION=True` to be useful — the factory silently drops the
    wrapper when DIARIZATION is off (no speaker tags means no primary
    to detect)."""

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
