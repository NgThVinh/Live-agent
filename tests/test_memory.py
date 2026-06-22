"""Tests for the multi-tier memory store."""

from __future__ import annotations

import pytest

from src.memory import MemoryStore
from src.schemas.transcript import TranscriptSegment


def _seg(text: str, end_ms: int = 100, kind: str = "final") -> TranscriptSegment:
    return TranscriptSegment(
        session_id="s1",
        speaker="patient",
        kind=kind,  # type: ignore[arg-type]
        text=text,
        start_ms=end_ms - 100,
        end_ms=end_ms,
    )


@pytest.mark.asyncio
async def test_short_term_is_a_ring_buffer():
    mem = MemoryStore(short_term_capacity=3, summarize_every_n_turns=2)
    for i in range(5):
        await mem.append_transcript(_seg(f"turn {i}"))
    snap = await mem.snapshot("s1")
    assert len(snap.short_term) == 3
    # Ring buffer keeps the most recent N
    assert [t.text for t in snap.short_term] == ["turn 2", "turn 3", "turn 4"]


@pytest.mark.asyncio
async def test_append_transcript_accepts_any_kind():
    """`append_transcript` is the in-process short-term writer; it
    does NOT filter on `kind`. The `SpeakerTurnBuffer` (the layer
    ABOVE this one) absorbs `kind="partial"` segments and never
    publishes them to the broker, so in production this writer only
    ever sees broker-path segments (`kind=None`). The writer itself
    accepts any kind defensively — the broker contract is the
    authoritative gatekeeper, not this function.

    Pre-refactor: this test asserted `partials_are_ignored` because
    the writer filtered on `seg.kind == "final"`. After the buffer
    became the sole broker publisher, `kind` is NEVER set on
    broker-path segments, so the writer's filter silently dropped
    every published turn and starved the Memory tab. The filter was
    removed; this test now pins the new contract.
    """
    mem = MemoryStore()
    await mem.append_transcript(_seg("a final", kind="final"))
    await mem.append_transcript(_seg("a partial", kind="partial"))
    await mem.append_transcript(_seg("no kind at all", kind=None))  # type: ignore[arg-type]
    snap = await mem.snapshot("s1")
    assert [t.text for t in snap.short_term] == [
        "a final",
        "a partial",
        "no kind at all",
    ]


@pytest.mark.asyncio
async def test_should_summarize_fires_every_n_turns():
    mem = MemoryStore(short_term_capacity=10, summarize_every_n_turns=3)
    assert mem.should_summarize("s1") is False
    for _ in range(3):
        await mem.append_transcript(_seg("x"))
    assert mem.should_summarize("s1") is True
    # Atomically claim the trigger the way the context worker does
    # before publishing, then mark it consumed the way the
    # summarization worker does on success.
    assert await mem.try_claim_summarize("s1") is True
    # While claimed, no further triggers fire.
    assert mem.should_summarize("s1") is False
    await mem.mark_summarized("s1")
    # Now should be False until 3 more turns come in.
    assert mem.should_summarize("s1") is False
    for _ in range(3):
        await mem.append_transcript(_seg("x"))
    assert mem.should_summarize("s1") is True


@pytest.mark.asyncio
async def test_summarize_claim_is_single_flight():
    """While a summarization trigger is in flight, a second
    `try_claim_summarize` returns False. Releasing it (e.g. after a
    failed Gemini call) allows the next turn to re-trigger."""
    mem = MemoryStore(short_term_capacity=10, summarize_every_n_turns=2)
    for _ in range(2):
        await mem.append_transcript(_seg("x"))
    assert mem.should_summarize("s1") is True
    assert await mem.try_claim_summarize("s1") is True
    # Re-claim is a no-op (returns False).
    assert await mem.try_claim_summarize("s1") is False
    # Failed summarization: release the claim so the next turn retries.
    await mem.release_summarize("s1")
    assert await mem.try_claim_summarize("s1") is True


@pytest.mark.asyncio
async def test_long_term_search_uses_keyword_overlap():
    mem = MemoryStore()
    results = await mem.long_term_search("chest pain ECG troponin", top_k=2)
    assert any("ECG" in f.body for f in results)


@pytest.mark.asyncio
async def test_clear_session_wipes_all_tiers():
    mem = MemoryStore()
    await mem.append_transcript(_seg("hello"))
    await mem.clear_session("s1")
    snap = await mem.snapshot("s1")
    assert snap.short_term == []
    assert snap.mid_term == []
