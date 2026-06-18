"""Schemas for the audio ingress. The wire format is JSON; binary audio is base64.

The `speaker` field is the *raw* identifier that the audio source provides —
either a channel label from a PBX (`agent_01`, `patient_01`), a Deepgram /
AssemblyAI diarization token (`SPEAKER_00`), or a user-supplied tag. The
RoleMapper (see `src/diarization/`) decides whether that raw label
corresponds to the live agent (practitioner), the patient, or someone else.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

# Raw speaker label — any string. The role mapper gives it meaning.
Speaker = str


class AudioChunk(BaseModel):
    """A single audio chunk as it arrives on the ingress WebSocket."""

    session_id: str = Field(..., description="Conversation / call id")
    speaker: Speaker = Field(
        ...,
        description=(
            "Raw speaker label (e.g. 'SPEAKER_00' from a diarization engine, "
            "or 'agent_01' from a channel-separated PBX). The role mapper "
            "turns this into a semantic SpeakerRole."
        ),
    )
    seq: int = Field(..., ge=0, description="Monotonic sequence number from the source")
    audio_b64: str = Field(
        ...,
        max_length=1_000_000,
        description=(
            "Base64-encoded raw bytes (e.g. PCM 16k mono). Capped at "
            "~1 MB so a malicious or buggy client cannot OOM the server "
            "by sending a multi-GB WebSocket frame."
        ),
    )
    sample_rate: int = Field(16000, description="Hz — for downstream STT engines")
    is_final: bool = Field(False, description="True on the last chunk of a speaker turn")


class AudioAck(BaseModel):
    """Server → client ack confirming a chunk was accepted."""

    session_id: str
    seq: int
    accepted: bool = True
