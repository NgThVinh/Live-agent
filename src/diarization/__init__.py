"""Diarization re-exports.

Two concerns live here, both pure functions / data on the post-STT side:

  * **Speaker diarization engines** (`engine.py`) — consume PCM audio
    and return labelled time ranges (e.g. `SPEAKER_00`).
    `DiarizationEngine` Protocol, `NoopDiarization`, `StubDiarization`,
    `PyannoteDiarization`, `PyannoteApiDiarization`, plus the
    `pick_dominant_speaker` alignment helper and `build_diarization`
    factory.

  * **Role mapping** (`service.py` + `mock_mapper.py`) — maps the raw
    diarization label emitted by the STT pipeline (or by the
    diarizer) to a semantic role (`PRACTITIONER` / `PATIENT` / `OTHER`).
    `RoleMapper` Protocol, `MockRoleMapper` (per-session override +
    heuristic fallback), plus `build_role_mapper` factory.
"""

from src.diarization.engine import (
    DiarizationEngine,
    DiarizedSegment,
    NoopDiarization,
    PyannoteApiDiarization,
    PyannoteDiarization,
    StubDiarization,
    build_diarization,
    pick_dominant_speaker,
)
from src.diarization.mock_mapper import MockRoleMapper
from src.diarization.service import RoleMapper

__all__ = [
    "DiarizationEngine",
    "DiarizedSegment",
    "MockRoleMapper",
    "NoopDiarization",
    "PyannoteApiDiarization",
    "PyannoteDiarization",
    "RoleMapper",
    "StubDiarization",
    "build_diarization",
    "build_role_mapper",
    "pick_dominant_speaker",
]


def build_role_mapper() -> RoleMapper:
    """The POC uses a heuristic mapper. Production swaps in DeepgramRoleMapper etc."""
    return MockRoleMapper()
