"""Tests for the mock STT service. Verifies the pipeline contract:

  * one final segment per `is_final=True` audio chunk
  * the script is followed end-to-end
  * partials are emitted alongside finals (when enabled)
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from src.schemas.audio import AudioChunk
from src.transcription import MockSttService


async def _chunks(turns: int, chunks_per_turn: int) -> AsyncIterator[AudioChunk]:
    """Yield `turns` speaker turns. Each turn = `chunks_per_turn` chunks, the last is_final."""
    for i in range(turns):
        for j in range(chunks_per_turn):
            yield AudioChunk(
                session_id="s1",
                speaker="agent" if i % 2 == 0 else "patient",
                seq=i * chunks_per_turn + j,
                audio_b64="AAAA",
                is_final=(j == chunks_per_turn - 1),
            )


@pytest.mark.asyncio
async def test_mock_stt_emits_one_final_per_turn():
    stt = MockSttService(chunk_duration_ms=10, emit_partials=False)
    finals = []
    async for seg in stt.transcribe("s1", _chunks(turns=5, chunks_per_turn=2)):
        if seg.kind == "final":
            finals.append(seg)
    assert len(finals) == 5
    # Scripted dialogue alternates practitioner / patient lines. The mock
    # now emits raw diarization labels (SPEAKER_00 / SPEAKER_01), so the
    # role mapping (tested separately) is what turns these into
    # PRACTITIONER / PATIENT.
    assert [s.speaker for s in finals] == [
        "SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00",
    ]


@pytest.mark.asyncio
async def test_mock_stt_emits_partials_before_finals():
    stt = MockSttService(chunk_duration_ms=1, emit_partials=True)
    segments = []
    async for seg in stt.transcribe("s1", _chunks(turns=2, chunks_per_turn=1)):
        segments.append(seg)
    # 2 turns × (1 partial + 1 final) = 4 segments
    assert [s.kind for s in segments] == ["partial", "final", "partial", "final"]


@pytest.mark.asyncio
async def test_mock_stt_continues_after_input_ends():
    """When `drain_after_end=True` and the input stream finishes, the mock
    should drain any remaining scripted lines so the dashboard doesn't sit
    silent at the end of an audio stream that ended before the script did."""

    stt = MockSttService(chunk_duration_ms=1, emit_partials=False, drain_after_end=True)
    # Feed fewer turns than the script has lines.
    finals = []
    async for seg in stt.transcribe("s1", _chunks(turns=2, chunks_per_turn=1)):
        if seg.kind == "final":
            finals.append(seg)
    # We only fed 2 is_final chunks, but the script is 20 lines. The mock
    # should drain the remainder regardless.
    assert len(finals) > 2
