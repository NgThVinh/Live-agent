"""STT factory.

Composes the LiveKit Deepgram plugin with `MultiSpeakerAdapter` based on
`DEEPGRAM_PRIMARY_SPEAKER_DETECTION`. Centralizing this composition here
means downstream code (`SessionBridge`, `LiveKitRoomManager`) only ever
sees a single `STT` instance — they don't need to know whether primary
detection is on or off.

`DEEPGRAM_DIARIZATION` is the master switch for speaker separation. When
off, the factory skips the MultiSpeakerAdapter regardless of
`PRIMARY_SPEAKER_DETECTION` (the adapter would have no speaker tags to
discriminate on) and passes `enable_diarization=False` to Deepgram.

When `DEEPGRAM_INTERIM_DIARIZATION` is true, the underlying Deepgram STT
is swapped for `DeepgramInterimSTT`, which retains `speaker_id` on
interim transcripts (the upstream plugin strips it). This lets the role
resolver tag segments as PATIENT / PRACTITIONER mid-utterance. This is
only meaningful when `DEEPGRAM_DIARIZATION` is also true — without
Deepgram emitting speaker tags, there is nothing to retain.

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

    Uses Deepgram Nova-3 (or nova-3-medical) by default. Optionally
    wraps with `MultiSpeakerAdapter` for primary-speaker detection
    (the dominant speaker = patient by default in our model).

    When `DIARIZATION` is off, Deepgram emits no speaker tags and the
    MultiSpeakerAdapter has nothing to discriminate on — so the factory
    drops the wrapper regardless of `PRIMARY_SPEAKER_DETECTION`. The
    bare Deepgram STT is returned and every segment carries an empty
    speaker label.
    """
    base_cls = DeepgramInterimSTT if settings.deepgram.INTERIM_DIARIZATION else deepgram.STT
    base = base_cls(
        model=settings.deepgram.MODEL,
        language=settings.deepgram.LANGUAGE,
        enable_diarization=settings.deepgram.DIARIZATION,
        # vad_events=True so we get END_OF_SPEECH events for downstream tracking
        vad_events=True,
        api_key=settings.deepgram.API_KEY or None,
        # Bypass `livekit.agents.utils.http_context.http_session()` — we
        # run outside the worker job context. The app owns the session.
        http_session=http_session,
    )

    # Primary-speaker detection is only meaningful when Deepgram emits
    # speaker tags. Without diarization there is no primary to detect,
    # so wrapping would be a silent no-op at best and a no-op that
    # allocates extra buffers at worst. Skip the wrapper explicitly.
    if settings.deepgram.PRIMARY_SPEAKER_DETECTION and settings.deepgram.DIARIZATION:
        return MultiSpeakerAdapter(
            stt=base,
            detect_primary_speaker=True,
        )

    return base
