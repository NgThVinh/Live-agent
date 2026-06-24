"""STT pipeline re-exports.

The transcription layer used to be a multi-backend STT abstraction
(`SttService` + per-backend implementations). With the LiveKit
integration the pipeline became:

  raw PCM (via LiveKit AudioStream) → STT (Deepgram plugin) →
  `STTEventAdapter` → `broker.publish(topic_transcript)`

The factory and the bridge live in this package so the call sites
read like `from src.transcription import build_stt, SessionBridge`.
"""

from __future__ import annotations

from src.transcription.event_adapter import STTEventAdapter
from src.transcription.factory import build_stt
from src.transcription.role_resolver import RoleResolver
from src.transcription.room_bridge import SessionBridge

__all__ = [
    "RoleResolver",
    "STTEventAdapter",
    "SessionBridge",
    "build_stt",
]