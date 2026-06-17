"""Tests for the in-process pub/sub broker."""

from __future__ import annotations

import asyncio

import pytest

from src.pubsub import MemoryBroker, topic_audio, topic_transcript
from src.schemas.audio import AudioChunk
from src.schemas.transcript import TranscriptSegment


@pytest.mark.asyncio
async def test_publish_delivers_to_exact_subscriber():
    broker = MemoryBroker()
    await broker.start()
    try:
        async with broker.subscribe(topic_audio("s1")) as sub:
            await broker.publish(
                topic_audio("s1"),
                AudioChunk(
                    session_id="s1", speaker="agent", seq=1, audio_b64="AAAA", is_final=False
                ),
            )
            msg = await asyncio.wait_for(sub.get(), timeout=1.0)
            assert isinstance(msg, AudioChunk)
            assert msg.seq == 1
    finally:
        await broker.stop()


@pytest.mark.asyncio
async def test_publish_is_isolated_per_session():
    broker = MemoryBroker()
    await broker.start()
    try:
        async with broker.subscribe(topic_audio("s1")) as s1, broker.subscribe(
            topic_audio("s2")
        ) as s2:
            await broker.publish(
                topic_audio("s1"),
                AudioChunk(session_id="s1", speaker="agent", seq=1, audio_b64="x", is_final=True),
            )
            # s2 receives nothing
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(s2.get(), timeout=0.1)
            # s1 receives the message
            msg = await asyncio.wait_for(s1.get(), timeout=0.5)
            assert msg.session_id == "s1"
    finally:
        await broker.stop()


@pytest.mark.asyncio
async def test_wildcard_subscriber_receives_all_sessions():
    broker = MemoryBroker()
    await broker.start()
    try:
        async with broker.subscribe("transcript.*") as sub:
            for sid in ("a", "b", "c"):
                await broker.publish(
                    topic_transcript(sid),
                    TranscriptSegment(
                        session_id=sid,
                        speaker="patient",
                        kind="final",
                        text=f"hello from {sid}",
                        start_ms=0,
                        end_ms=1000,
                    ),
                )
            received = []
            for _ in range(3):
                msg = await asyncio.wait_for(sub.get(), timeout=0.5)
                received.append(msg.session_id)
            assert sorted(received) == ["a", "b", "c"]
    finally:
        await broker.stop()


@pytest.mark.asyncio
async def test_publish_before_start_raises():
    broker = MemoryBroker()
    with pytest.raises(RuntimeError):
        await broker.publish(topic_audio("s1"), AudioChunk(session_id="s1", speaker="agent", seq=0, audio_b64="x"))


@pytest.mark.asyncio
async def test_subscription_unsubscribes_on_exit():
    broker = MemoryBroker()
    await broker.start()
    async with broker.subscribe(topic_audio("s1")):
        assert len(broker._subs) == 1  # noqa: SLF001
    assert broker._subs == []  # noqa: SLF001
    await broker.stop()
