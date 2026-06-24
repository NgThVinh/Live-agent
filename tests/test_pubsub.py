"""Tests for the in-process MemoryBroker.

The broker is the backbone of every worker → worker and worker → UI
hop in the pipeline. These tests cover:

- basic publish + subscribe round-trip
- fan-out: two subscribers on the same topic each see the message
- isolation: messages on different topics don't leak
- wildcard subscriptions
"""

from __future__ import annotations

import asyncio

import pytest

from src.pubsub import MemoryBroker, topic_transcript
from src.schemas.transcript import TranscriptSegment


@pytest.mark.asyncio
async def test_publish_and_subscribe_round_trip() -> None:
    broker = MemoryBroker()
    await broker.start()
    try:
        seg = TranscriptSegment(
            session_id="s1",
            speaker="agent",
            text="hello",
            start_ms=0,
            end_ms=500,
        )
        async with broker.subscribe(topic_transcript("s1")) as sub:
            await broker.publish(topic_transcript("s1"), seg)
            received = await asyncio.wait_for(sub.get(), timeout=1.0)
            assert received.text == "hello"
            assert received.session_id == "s1"
    finally:
        await broker.stop()


@pytest.mark.asyncio
async def test_two_subscribers_each_receive_message() -> None:
    broker = MemoryBroker()
    await broker.start()
    try:
        async with broker.subscribe(topic_transcript("s1")) as s1:
            async with broker.subscribe(topic_transcript("s1")) as s2:
                seg = TranscriptSegment(
                    session_id="s1", speaker="agent", text="x", start_ms=0, end_ms=1
                )
                await broker.publish(topic_transcript("s1"), seg)
                a = await asyncio.wait_for(s1.get(), timeout=1.0)
                b = await asyncio.wait_for(s2.get(), timeout=1.0)
                assert a.text == "x"
                assert b.text == "x"
    finally:
        await broker.stop()


@pytest.mark.asyncio
async def test_topics_are_isolated() -> None:
    broker = MemoryBroker()
    await broker.start()
    try:
        seg_s1 = TranscriptSegment(
            session_id="s1", speaker="agent", text="one", start_ms=0, end_ms=1
        )
        seg_s2 = TranscriptSegment(
            session_id="s2", speaker="agent", text="two", start_ms=0, end_ms=1
        )
        async with broker.subscribe(topic_transcript("s1")) as sub_s1:
            async with broker.subscribe(topic_transcript("s2")) as sub_s2:
                await broker.publish(topic_transcript("s1"), seg_s1)
                await broker.publish(topic_transcript("s2"), seg_s2)
                got1 = await asyncio.wait_for(sub_s1.get(), timeout=1.0)
                got2 = await asyncio.wait_for(sub_s2.get(), timeout=1.0)
                assert got1.text == "one"
                assert got2.text == "two"
    finally:
        await broker.stop()


@pytest.mark.asyncio
async def test_wildcard_subscription_matches_all_sessions() -> None:
    """A subscriber on `transcript.*` should receive messages from every
    session that publishes on a `transcript.<id>` topic."""
    broker = MemoryBroker()
    await broker.start()
    try:
        from src.pubsub import topic_wildcard

        async with broker.subscribe(topic_wildcard("transcript.")) as sub:
            for sid in ("a", "b", "c"):
                await broker.publish(
                    topic_transcript(sid),
                    TranscriptSegment(
                        session_id=sid, speaker="x", text=sid, start_ms=0, end_ms=1
                    ),
                )
            seen = set()
            for _ in range(3):
                msg = await asyncio.wait_for(sub.get(), timeout=1.0)
                seen.add(msg.session_id)
            assert seen == {"a", "b", "c"}
    finally:
        await broker.stop()