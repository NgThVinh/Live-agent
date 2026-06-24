"""STT factory.

Composes the LiveKit Deepgram plugin with `MultiSpeakerAdapter` based on
`DEEPGRAM_PRIMARY_SPEAKER_DETECTION`. Centralizing this composition here
means downstream code (`SessionBridge`, `LiveKitRoomManager`) only ever
sees a single `STT` instance — they don't need to know whether primary
detection is on or off.

When `DEEPGRAM_INTERIM_DIARIZATION` is true, the underlying Deepgram STT
is swapped for `DeepgramInterimSTT`, which retains `speaker_id` on
interim transcripts (the upstream plugin strips it). This lets the role
resolver tag segments as PATIENT / PRACTITIONER mid-utterance.

`use_vad` is not yet implemented (no Silero plugin added). When set, this
factory will wrap with `StreamAdapter(STT, vad=SileroVAD())` to provide
micro-segment control.

Why `http_session` is passed in
--------------------------------
The Deepgram plugin (like all livekit-plugins) calls
`livekit.agents.utils.http_context.http_session()` to get its
`aiohttp.ClientSession`. That helper raises unless code runs inside a
`livekit.agents` worker job context. We don't run the worker — we
drive `STT.stream()` from FastAPI directly. The supported escape hatch
is to provide our own `aiohttp.ClientSession` at plugin construction;
its lifecycle is then our responsibility (create in app lifespan,
close on shutdown).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from livekit.agents.stt import STT
from livekit.agents.stt.multi_speaker_adapter import MultiSpeakerAdapter
from livekit.plugins import deepgram

from src.config import Settings
from src.transcription.deepgram_interim import DeepgramInterimSTT

if TYPE_CHECKING:
    import aiohttp


def build_stt(
    settings: Settings,
    *,
    http_session: aiohttp.ClientSession | None = None,
) -> STT:
    """Build the STT pipeline.

    Always uses Deepgram Nova-3 (or nova-3-medical) with diarization on.
    Optionally wraps with `MultiSpeakerAdapter` for primary-speaker
    detection (the dominant speaker = patient by default in our model).
    """
    base_cls = DeepgramInterimSTT if settings.deepgram.INTERIM_DIARIZATION else deepgram.STT
    base = base_cls(
        model=settings.deepgram.MODEL,
        language=settings.deepgram.LANGUAGE,
        enable_diarization=True,
        # vad_events=True so we get END_OF_SPEECH events for downstream tracking
        vad_events=True,
        api_key=settings.deepgram.API_KEY or None,
        # Bypass `livekit.agents.utils.http_context.http_session()` — we
        # run outside the worker job context. The app owns the session.
        http_session=http_session,
    )

    if settings.deepgram.PRIMARY_SPEAKER_DETECTION:
        return MultiSpeakerAdapter(
            stt=base,
            detect_primary_speaker=True,
        )

    return base
