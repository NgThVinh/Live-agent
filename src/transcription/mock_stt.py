"""Mock STT — pretends to transcribe audio into clinical dialogue.

The POC does not call any third-party STT service. Instead, this service
consumes audio chunks, paces itself to look like a real engine
(~one segment per `chunk_duration_ms`), and emits a scripted doctor-
patient dialogue. Replace with Deepgram / Whisper at production time.

The dialogue is intentionally clinically interesting so the copilot
agent has something to react to (chest pain → ECG alert, A1c → diabetes
protocol, billing codes, etc).

3rd-Party Observer note
-----------------------
The mock STT mimics a real diarization-enabled engine. It does NOT
label turns as "agent" / "patient" — those are *role* labels, decided
upstream by the source. Instead it emits raw diarization labels
(`SPEAKER_00`, `SPEAKER_01`) which is what Deepgram and AssemblyAI
return. The downstream `RoleMapper` decides which label corresponds
to the live agent (the practitioner with the UI) vs the patient vs
others. The heuristic mapper in `src.diarization.mock_mapper` would
fall back to OTHER for these labels, so the demo UI uses the explicit
"I am speaker N" override (POST /api/v1/test/set-speaker).
"""

from __future__ import annotations

import asyncio
import base64
import random
import time
from collections.abc import AsyncIterator
from typing import Literal

from src.logger import logger
from src.schemas.audio import AudioChunk
from src.schemas.transcript import TranscriptSegment
from src.transcription.service import SttService

# Raw diarization labels — what a real STT (Deepgram, AssemblyAI) returns.
# In production these come from the STT pipeline; here we script them.
# The mapping to PRACTITIONER / PATIENT / OTHER is the role mapper's job.
_PRACTITIONER_LABEL = "SPEAKER_00"  # the doctor, doctor channel, etc.
_PATIENT_LABEL = "SPEAKER_01"  # the patient, patient channel, etc.
Speaker = str  # raw diarization label

# A scripted clinical encounter, ~3 minutes of dialogue. Each line is
# one "utterance" the mock STT will emit. The pacing comes from
# `chunk_duration_ms` × chunks consumed.
_DIALOGUE: list[tuple[Speaker, str]] = [
    (_PRACTITIONER_LABEL, "Good morning, Mr. Johnson. What brings you in today?"),
    (_PATIENT_LABEL, "I've been having chest pain on and off for the past three days."),
    (_PRACTITIONER_LABEL, "Can you describe the pain? Is it sharp or dull?"),
    (_PATIENT_LABEL, "It's a pressure-like pain, mostly on the left side. It gets worse when I walk."),
    (_PRACTITIONER_LABEL, "Does the pain radiate to your arm or jaw?"),
    (_PATIENT_LABEL, "Sometimes to my left arm, yes. And I feel short of breath with it."),
    (_PRACTITIONER_LABEL, "Any history of high blood pressure, diabetes, or heart disease in your family?"),
    (_PATIENT_LABEL, "My father had a heart attack at 55. I have hypertension myself."),
    (_PRACTITIONER_LABEL, "I want to do an ECG right away and check your troponin levels. We may also need a chest X-ray."),
    (_PATIENT_LABEL, "Okay, doctor. I'm a little worried."),
    (_PRACTITIONER_LABEL, "That's understandable. Let's get the workup started and we'll know more shortly."),
    (_PRACTITIONER_LABEL, "I also want to check your A1c today. When was your last test?"),
    (_PATIENT_LABEL, "I think it was about six months ago. My doctor said it was 7.8."),
    (_PRACTITIONER_LABEL, "Alright. We'll repeat it. In the meantime, are you taking your metformin regularly?"),
    (_PATIENT_LABEL, "Honestly, I forget some evenings. Maybe three times a week I skip it."),
    (_PRACTITIONER_LABEL, "Let's talk about setting a phone reminder. Skipping doses is a common reason A1c trends up."),
    (_PATIENT_LABEL, "That makes sense. I'll try harder."),
    (_PRACTITIONER_LABEL, "Here's a summary of what we'll do: ECG, troponin, chest X-ray, A1c, and a lipid panel. I'll see you back in a week to review everything."),
    (_PATIENT_LABEL, "Thank you, doctor. I feel better just talking about it."),
    (_PRACTITIONER_LABEL, "Of course. The nurse will be in shortly to draw blood."),
]


class MockSttService(SttService):
    """Paced, scripted STT replacement.

    The mock listens to audio chunks (we don't care about their bytes) and
    emits one transcript segment per ~`chunk_duration_ms` of audio consumed.
    """

    def __init__(
        self,
        chunk_duration_ms: int = 600,
        dialogue: list[tuple[Speaker, str]] | None = None,
        emit_partials: bool = True,
        drain_after_end: bool = False,
    ) -> None:
        self._chunk_ms = chunk_duration_ms
        self._dialogue = dialogue or _DIALOGUE
        self._emit_partials = emit_partials
        self._drain_after_end = drain_after_end

    async def transcribe(  # type: ignore[override]
        self,
        session_id: str,
        chunks: AsyncIterator[AudioChunk],
    ) -> AsyncIterator[TranscriptSegment]:
        # The mock mimics a real diarization-enabled STT (Deepgram,
        # AssemblyAI). The raw diarization label comes from the SCRIPT,
        # not from the input chunk — the source doesn't know who's
        # speaking, only the STT engine does after diarization runs.
        line_idx = 0
        current_turn_audio_ms = 0
        current_turn_start_ms = 0

        async for chunk in chunks:
            current_turn_audio_ms += self._chunk_ms

            if chunk.is_final and line_idx < len(self._dialogue):
                speaker, text = self._dialogue[line_idx]
                line_idx += 1

                if self._emit_partials:
                    words = text.split(" ")
                    cut = max(1, len(words) // 2)
                    yield TranscriptSegment(
                        session_id=session_id,
                        speaker=speaker,
                        kind="partial",
                        text=" ".join(words[:cut]) + " ...",
                        start_ms=current_turn_start_ms,
                        end_ms=current_turn_start_ms + current_turn_audio_ms // 2,
                    )
                    await asyncio.sleep(self._chunk_ms / 1000.0 / 4.0)

                yield TranscriptSegment(
                    session_id=session_id,
                    speaker=speaker,
                    kind="final",
                    text=text,
                    start_ms=current_turn_start_ms,
                    end_ms=current_turn_start_ms + current_turn_audio_ms,
                    confidence=round(random.uniform(0.85, 0.99), 2),
                )
                logger.debug(
                    "STT final session={} speaker={} text={!r}",
                    session_id,
                    speaker,
                    text,
                )

                current_turn_audio_ms = 0
                current_turn_start_ms = (current_turn_start_ms + self._chunk_ms) % (10_000)

        if not self._drain_after_end:
            return
        while line_idx < len(self._dialogue):
            speaker, text = self._dialogue[line_idx]
            line_idx += 1
            yield TranscriptSegment(
                session_id=session_id,
                speaker=speaker,
                kind="final",
                text=text,
                start_ms=current_turn_start_ms,
                end_ms=current_turn_start_ms + self._chunk_ms,
            )


def decode_audio_chunk(chunk: AudioChunk) -> bytes:
    """Helper for real STT engines that need raw PCM. Kept here for completeness."""
    return base64.b64decode(chunk.audio_b64)


def _now_ms() -> int:
    return int(time.time() * 1000)
