"""STT factory.

Composes the LiveKit Deepgram plugin with `MultiSpeakerAdapter` based on
`DEEPGRAM_PRIMARY_SPEAKER_DETECTION`. Centralizing this composition here
means downstream code (`SessionBridge`, `LiveKitRoomManager`) only ever
sees a single `STT` instance — they don't need to know whether primary
detection is on or off.

`use_vad` is not yet implemented (no Silero plugin added). When set, this
factory will wrap with `StreamAdapter(STT, vad=SileroVAD())` to provide
micro-segment control.
"""

from __future__ import annotations

from livekit.agents.stt import STT
from livekit.agents.stt.multi_speaker_adapter import MultiSpeakerAdapter
from livekit.plugins import deepgram

from src.config import Settings


def build_stt(settings: Settings) -> STT:
    """Build the STT pipeline.

    Always uses Deepgram Nova-3 (or nova-3-medical) with diarization on.
    Optionally wraps with `MultiSpeakerAdapter` for primary-speaker
    detection (the dominant speaker = patient by default in our model).
    """
    base = deepgram.STT(
        model=settings.deepgram.MODEL,
        language=settings.deepgram.LANGUAGE,
        enable_diarization=True,
        # vad_events=True so we get END_OF_SPEECH events for downstream tracking
        vad_events=True,
        api_key=settings.deepgram.API_KEY or None,
    )

    if settings.deepgram.PRIMARY_SPEAKER_DETECTION:
        return MultiSpeakerAdapter(
            stt=base,
            detect_primary_speaker=True,
        )

    return base
