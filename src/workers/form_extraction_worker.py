"""FormExtractionWorker — owns the per-session buffer + form-extractor LLM.

Subscribes to `transcript.*`. For each final stitched segment:
  1. Append to the per-session `FormBuffer`.
  2. Evaluate the buffer's trigger conditions.
  3. On trigger, call the form-extractor agent and publish a
     `FormUpdate` to `form_update.<sid>`. Persist the released
     segments + the update to `PersistentStore`. Clear the buffer.

`CopilotWorker` is a separate worker subscribing to the same
`transcript.*` topic — the copilot path is intentionally untouched.

`SessionBridge.aclose()` calls `request_force_flush(sid)` to drain
any pending buffer for that session before disconnecting. The
bridge does NOT block on the resulting LLM call.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, cast

from pydantic_ai import Agent

# Import the module, not the symbol, so tests can monkey-patch
# `src.agents.build_extractor_agent`.
from src import agents as _agents_module
from src.agents.form_registry import FormSpec
from src.agents.schemas import ExtractionAgentOutput
from src.config.scribe import GatekeeperSettings
from src.logger import logger
from src.memory import MemoryStore
from src.persistence import PersistentStore
from src.pubsub import MessageBroker, topic_form_update, topic_wildcard
from src.schemas.form_update import FormUpdate
from src.schemas.transcript import TranscriptSegment
from src.workers.base import Worker
from src.workers.form_buffer import FormBuffer, ReleaseReason


class FormExtractionWorker(Worker):
    """One process-wide worker. Buffers per-session transcripts and
    fires the form-extractor LLM when the buffer crosses a threshold.
    """

    def __init__(
        self,
        broker: MessageBroker,
        memory: MemoryStore | None,
        settings: GatekeeperSettings,
        persistent_store: PersistentStore | None,
        *,
        form_spec: FormSpec | None = None,
        build_extractor_agent: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(broker)
        self._memory = memory
        self._settings = settings
        self._persistent = persistent_store
        self._keywords = [kw.strip().lower() for kw in settings.KEYWORDS.split(",") if kw.strip()]
        self._buffers: dict[str, FormBuffer] = {}
        self._force_flush: dict[str, asyncio.Event] = {}
        self._form_spec = form_spec
        self._build_extractor_agent = (
            build_extractor_agent
            if build_extractor_agent is not None
            else _agents_module.build_extractor_agent
        )
        self.name = "form_extraction"

    # -------- public API --------

    def request_force_flush(self, session_id: str) -> None:
        """Mark a session for force-flush. The main loop drains it on
        its next iteration. No-op if the session is unknown — the
        flush simply fires on the next segment for that session."""
        ev = self._force_flush.get(session_id)
        if ev is None:
            ev = asyncio.Event()
            self._force_flush[session_id] = ev
        ev.set()
        # Also mark the buffer so `should_release` returns FORCE
        # immediately, even if a segment races us.
        buf = self._buffers.get(session_id)
        if buf is not None:
            buf.force_flush()

    # -------- loop --------

    async def run(self) -> None:
        async with self.broker.subscribe(topic_wildcard("transcript.")) as sub:
            await self._mark_ready()
            while not self.is_stopping:
                # 1. Drain any force-flushes that arrived while we
                #    were idle. Independent of new transcript traffic.
                await self._drain_force_flushes()

                # 2. Wait briefly for the next segment; otherwise loop
                #    and re-check force flushes.
                try:
                    msg = await sub.get(timeout=0.1)
                except asyncio.TimeoutError:
                    continue
                seg = (
                    TranscriptSegment.model_validate(msg)
                    if isinstance(msg, dict)
                    else msg
                )
                await self._on_segment(seg)

    async def _on_segment(self, seg: TranscriptSegment) -> None:
        buf = self._buffers.get(seg.session_id)
        if buf is None:
            buf = FormBuffer(
                n_turns=self._settings.N_TURNS,
                max_buffer_ms=self._settings.MAX_BUFFER_MS,
                keywords=self._keywords,
                speaker_change_triggers=self._settings.SPEAKER_CHANGE_TRIGGERS,
            )
            self._buffers[seg.session_id] = buf
        buf.append(seg)
        self.record_activity(
            "segments_appended",
            pending_sessions=self._pending_snapshot(),
        )
        reason = buf.should_release()
        if reason is not None:
            await self._release(seg.session_id, reason)

    async def _drain_force_flushes(self) -> None:
        for sid, ev in list(self._force_flush.items()):
            if not ev.is_set():
                continue
            buf = self._buffers.get(sid)
            if buf is None or buf.is_empty:
                # Nothing to flush. Clear the flag and move on.
                ev.clear()
                self._force_flush.pop(sid, None)
                continue
            await self._release(sid, ReleaseReason.FORCE)
            ev.clear()
            self._force_flush.pop(sid, None)

    async def _release(self, session_id: str, reason: ReleaseReason) -> None:
        buf = self._buffers.get(session_id)
        if buf is None or buf.is_empty:
            return
        segments = buf.release()
        text = " ".join(s.text.strip() for s in segments).strip()
        if not text:
            return

        # Build the prompt. With INCLUDE_MEMORY_IN_EXTRACTOR we add a
        # memory block; otherwise we send just the text (legacy behavior).
        if self._settings.INCLUDE_MEMORY_IN_EXTRACTOR and self._memory is not None:
            snapshot = await self._memory.snapshot(session_id)
            prompt = _build_prompt_with_memory(text, snapshot)
        else:
            prompt = text

        try:
            agent = cast(Agent, self._build_extractor_agent())
            result = await agent.run(prompt)
            if result is None:
                logger.error("Extractor agent returned None for session={}", session_id)
                return
            out: ExtractionAgentOutput = result.output
            if out is None:
                logger.error("Extractor agent returned output=None for session={}", session_id)
                return
            non_empty = out.non_empty()
            if not non_empty:
                logger.debug("Extractor produced empty payload for session={}", session_id)
                # Persist a "no-op" release marker so the audit log shows
                # we tried. Without this the JSONL would be silent.
                if self._persistent is not None:
                    for seg in segments:
                        self._persistent.enqueue_transcript(seg)
                return
            # Filter against FormSpec: a defensive layer against LLM
            # hallucinations. Drop unknown fields with a warning.
            fields = non_empty
            if self._form_spec is not None:
                allowed = set(self._form_spec.fields)
                dropped = [k for k in fields if k not in allowed]
                for k in dropped:
                    logger.warning(
                        "FormExtractionWorker dropping unknown field {} for session={}",
                        k, session_id,
                    )
                fields = {k: v for k, v in fields.items() if k in allowed}
            update = FormUpdate(
                session_id=session_id,
                fields=fields,
                source_text=text,
            )
            await self.broker.publish(topic_form_update(session_id), update)
            logger.info(
                "FormUpdate session={} reason={} keys={}",
                session_id, reason.value, sorted(fields.keys()),
            )
            # Persist the released segments + the form update.
            if self._persistent is not None:
                for seg in segments:
                    self._persistent.enqueue_transcript(seg)
                self._persistent.enqueue_form_update(update)
            self.record_activity(
                "form_updates_emitted",
                last_reason=reason.value,
                last_fields=sorted(fields.keys()),
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception(
                "Extractor call failed for session={} reason={}: {!r}",
                session_id, reason.value, exc,
            )

    def _pending_snapshot(self) -> list[dict[str, object]]:
        return [
            {
                "session_id": sid,
                "segment_count": len(buf._segments),  # type: ignore[attr-defined]
                "age_ms": buf.age_ms(),
            }
            for sid, buf in self._buffers.items()
            if not buf.is_empty
        ]


def _build_prompt_with_memory(text: str, snapshot: Any) -> str:
    """Build the extractor prompt with a memory block. The agent
    contract is unchanged — only the prompt template changes."""
    lines: list[str] = [f"Released text: {text!r}"]
    if snapshot.mid_term:
        lines.append("\nMid-term summaries so far:")
        for s in snapshot.mid_term[-3:]:
            lines.append(f"- {s.text}")
    if snapshot.short_term:
        lines.append("\nRecent turns (raw speaker label):")
        for t in snapshot.short_term[-5:]:
            lines.append(f"  [{t.speaker}] {t.text}")
    if snapshot.long_term:
        lines.append("\nRelevant long-term facts:")
        for f in snapshot.long_term:
            lines.append(f"- {f.title}: {f.body}")
    return "\n".join(lines)
