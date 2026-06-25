"""FormExtractionWorker — owns the per-session buffer + form-extractor LLM.

Subscribes to `transcript.*`. For each final stitched segment:
  1. Append to the per-session `FormBuffer`.
  2. Evaluate the buffer's trigger conditions.
  3. On trigger, call the form-extractor agent and write the validated
     fields to the per-session Y.Doc via `YBridge.agent_update`. With
     a Y.Doc wired in, the broker publish path is bypassed (the bridge
     already enqueues the `form_update` audit event). Persist the
     released segments to `PersistentStore`. Clear the buffer.

`CopilotWorker` is a separate worker subscribing to the same
`transcript.*` topic — the copilot path is intentionally untouched.

`SessionBridge.aclose()` calls `request_force_flush(sid)` to drain
any pending buffer for that session before disconnecting. The
bridge does NOT block on the resulting LLM call.

Two construction modes coexist:

  - **YAML-driven (preferred).** Pass `spec_resolver` (maps
    `session_id` → `FormYamlSpec`) and `y_bridge_factory` (maps
    `session_id` → `YBridge`). The worker builds the agent from the
    YAML spec, validates the LLM output against the spec's JSON
    Schema, and writes the result through the Y.Doc.

  - **Legacy back-compat.** Without a `spec_resolver` the worker
    falls back to the hard-coded `OutpatientExamExtraction` agent
    and the `broker.publish(topic_form_update(...))` path. This keeps
    the existing tests green until Task 8 removes the legacy module.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

from pydantic_ai import Agent

# Import the module, not the symbol, so tests can monkey-patch
# `src.agents.build_extractor_agent`.
from src.agents.extractor import (
    _build_extractor_agent as _legacy_build_extractor_agent,
)
from src.agents.extractor import (
    build_extractor_agent,
    validate_against_output_schema,
)
from src.agents.form_registry import FormSpec
from src.agents.schemas import ExtractionAgentOutput
from src.config.scribe import FormExtractionSettings
from src.logger import logger
from src.memory import MemoryStore
from src.persistence import PersistentStore
from src.pubsub import MessageBroker, topic_form_update, topic_wildcard
from src.schemas.form_update import FormUpdate
from src.schemas.transcript import TranscriptSegment
from src.workers.base import Worker
from src.workers.form_buffer import FormBuffer, ReleaseReason

if TYPE_CHECKING:
    from src.forms_runtime.spec import FormYamlSpec
    from src.forms_runtime.y_bridge import YBridge


class FormExtractionWorker(Worker):
    """One process-wide worker. Buffers per-session transcripts and
    fires the form-extractor LLM when the buffer crosses a threshold.
    """

    def __init__(
        self,
        broker: MessageBroker,
        memory: MemoryStore | None,
        settings: FormExtractionSettings,
        persistent_store: PersistentStore | None,
        *,
        form_spec: FormSpec | None = None,
        build_extractor_agent: Callable[[], Any] | None = None,
        spec_resolver: Callable[[str], "FormYamlSpec"] | None = None,
        y_bridge_factory: Callable[[str], "YBridge"] | None = None,
    ) -> None:
        super().__init__(broker)
        self._memory = memory
        self._settings = settings
        self._persistent = persistent_store
        self._keywords = [kw.strip().lower() for kw in settings.KEYWORDS.split(",") if kw.strip()]
        self._buffers: dict[str, FormBuffer] = {}
        self._force_flush: dict[str, asyncio.Event] = {}
        self._form_spec = form_spec
        # YAML-driven mode. Cache built agents per session — pydantic-ai
        # Agent construction is cheap-ish but the underlying model
        # client should not be rebuilt on every transcript segment.
        self._spec_resolver = spec_resolver
        self._y_bridge_factory = y_bridge_factory
        self._agents_by_session: dict[str, Agent[None, dict]] = {}
        # Legacy back-compat — tests inject a stub here. Default to the
        # no-arg `_build_extractor_agent` factory (the YAML-driven
        # `build_extractor_agent(spec)` requires a `FormYamlSpec` and
        # is used only by `_get_yaml_agent`).
        self._build_extractor_agent = (
            build_extractor_agent
            if build_extractor_agent is not None
"""FormExtractionWorker — owns the per-session buffer + form-extractor LLM.

Subscribes to `transcript.*`. For each final stitched segment:
  1. Append to the per-session `FormBuffer`.
  2. Evaluate the buffer's trigger conditions.
  3. On trigger, call the form-extractor agent and write the validated
     fields to the per-session Y.Doc via `YBridge.agent_update`. With
     a Y.Doc wired in, the broker publish path is bypassed (the bridge
     already enqueues the `form_update` audit event). Persist the
     released segments to `PersistentStore`. Clear the buffer.

`CopilotWorker` is a separate worker subscribing to the same
`transcript.*` topic — the copilot path is intentionally untouched.

`SessionBridge.aclose()` calls `request_force_flush(sid)` to drain
any pending buffer for that session before disconnecting. The
bridge does NOT block on the resulting LLM call.

Two construction modes coexist:

  - **YAML-driven (preferred).** Pass `spec_resolver` (maps
    `session_id` → `FormYamlSpec`) and `y_bridge_factory` (maps
    `session_id` → `YBridge`). The worker builds the agent from the
    YAML spec, validates the LLM output against the spec's JSON
    Schema, and writes the result through the Y.Doc.

  - **Legacy back-compat.** Without a `spec_resolver` the worker
    falls back to the hard-coded `OutpatientExamExtraction` agent
    and the `broker.publish(topic_form_update(...))` path. This keeps
    the existing tests green until Task 8 removes the legacy module.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

from pydantic_ai import Agent

# Import the module, not the symbol, so tests can monkey-patch
# `src.agents.build_extractor_agent`.
from src.agents.extractor import (
    _build_extractor_agent as _legacy_build_extractor_agent,
)
from src.agents.extractor import (
    build_extractor_agent,
    validate_against_output_schema,
)
from src.agents.form_registry import FormSpec
from src.agents.schemas import ExtractionAgentOutput
from src.config.scribe import FormExtractionSettings
from src.logger import logger
from src.memory import MemoryStore
from src.persistence import PersistentStore
from src.pubsub import MessageBroker, topic_form_update, topic_wildcard
from src.schemas.form_update import FormUpdate
from src.schemas.transcript import TranscriptSegment
from src.workers.base import Worker
from src.workers.form_buffer import FormBuffer, ReleaseReason

if TYPE_CHECKING:
    from src.forms_runtime.spec import FormYamlSpec
    from src.forms_runtime.y_bridge import YBridge


class FormExtractionWorker(Worker):
    """One process-wide worker. Buffers per-session transcripts and
    fires the form-extractor LLM when the buffer crosses a threshold.
    """

    def __init__(
        self,
        broker: MessageBroker,
        memory: MemoryStore | None,
        settings: FormExtractionSettings,
        persistent_store: PersistentStore | None,
        *,
        form_spec: FormSpec | None = None,
        build_extractor_agent: Callable[[], Any] | None = None,
        spec_resolver: Callable[[str], "FormYamlSpec"] | None = None,
        y_bridge_factory: Callable[[str], "YBridge"] | None = None,
    ) -> None:
        super().__init__(broker)
        self._memory = memory
        self._settings = settings
        self._persistent = persistent_store
        self._keywords = [kw.strip().lower() for kw in settings.KEYWORDS.split(",") if kw.strip()]
        self._buffers: dict[str, FormBuffer] = {}
        self._force_flush: dict[str, asyncio.Event] = {}
        self._form_spec = form_spec
        # YAML-driven mode. Cache built agents per session — pydantic-ai
        # Agent construction is cheap-ish but the underlying model
        # client should not be rebuilt on every transcript segment.
        self._spec_resolver = spec_resolver
        self._y_bridge_factory = y_bridge_factory
        self._agents_by_session: dict[str, Agent[None, dict]] = {}
        # Legacy back-compat — tests inject a stub here. Default to the
        # no-arg `_build_extractor_agent` factory (the YAML-driven
        # `build_extractor_agent(spec)` requires a `FormYamlSpec` and
        # is used only by `_get_yaml_agent`).
        self._build_extractor_agent = (
            build_extractor_agent if build_extractor_agent is not None else _legacy_build_extractor_agent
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

    # -------- YAML / legacy release paths --------

    async def _release(self, session_id: str, reason: ReleaseReason) -> None:
        if self._spec_resolver is not None and self._y_bridge_factory is not None:
            await self._release_yaml(session_id, reason)
        else:
            await self._release_legacy(session_id, reason)

    async def _release_yaml(self, session_id: str, reason: ReleaseReason) -> None:
        """YAML-driven path: build the agent from the resolved spec,
        run it, validate against the spec's JSON Schema, and write the
        result to the per-session Y.Doc via `YBridge.agent_update`.

        On schema validation failure: one retry with feedback
        appended to the prompt; on the second failure: log + skip.
        """
        buf = self._buffers.get(session_id)
        if buf is None or buf.is_empty:
            return
        segments = buf.release()
        text = " ".join(s.text.strip() for s in segments).strip()
        if not text:
            return

        spec = self._spec_resolver(session_id)  # type: ignore[misc]
        agent = self._get_yaml_agent(session_id, spec)

        # One prompt; on validation failure retry once with feedback.
        # On the second failure we skip silently — the audit log only
        # captures segments we actually tried to extract from.
        payload = await self._run_yaml_extraction(agent, spec, text)
        if payload is None:
            return
        non_empty = {k: v for k, v in payload.items() if v not in (None, "", [])}
        if not non_empty:
            logger.debug("YAML extractor produced empty payload for session={}", session_id)
            if self._persistent is not None:
                for seg in segments:
                    self._persistent.enqueue_transcript(seg)
            return

        # Write through the Y.Doc. The bridge enqueues its own
        # `form_update` audit event, so we do NOT also publish to the
        # broker (avoid duplicate FormUpdate events for one release).
        try:
            bridge = self._y_bridge_factory(session_id)  # type: ignore[misc]
        except Exception as exc:  # noqa: BLE001
            logger.exception(
                "y_bridge_factory raised for session={}: {!r}",
                session_id, exc,
            )
            return
        bridge.agent_update(non_empty, source_text=text)
        logger.info(
            "Y.Doc agent_update session={} reason={} keys={}",
            session_id, reason.value, sorted(non_empty.keys()),
        )
        # Persist released segments only — the bridge already enqueued
        # the form_update line.
        if self._persistent is not None:
            for seg in segments:
                self._persistent.enqueue_transcript(seg)
        self.record_activity(
            "form_updates_emitted",
            last_reason=reason.value,
            last_fields=sorted(non_empty.keys()),
        )

    async def _run_yaml_extraction(
        self,
        agent: Agent[None, dict],
        spec: "FormYamlSpec",
        text: str,
    ) -> dict[str, Any] | None:
        """Run the YAML agent; retry once on validation failure with
        a feedback line. Returns the validated dict, or None if both
        attempts failed (caller should skip + log).
        """
        prompt = self._build_yaml_prompt(spec, text, feedback=None)
        try:
            result = await agent.run(prompt)
            payload = self._extract_payload(result)
            if payload is not None:
                validate_against_output_schema(spec, payload)
                return payload
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "YAML extractor first attempt failed for spec={}: {!r}",
                spec.type, exc,
            )
            # fall through to retry with feedback

        # One retry with a feedback line so the model can self-correct.
        try:
            result = await agent.run(self._build_yaml_prompt(spec, text, feedback="retry"))
            payload = self._extract_payload(result)
            if payload is None:
                logger.warning(
                    "YAML extractor retry returned no payload for spec={}",
                    spec.type,
                )
                return None
            validate_against_output_schema(spec, payload)
            return payload
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "YAML extractor retry failed for spec={}: {!r} — skipping release",
                spec.type, exc,
            )
            return None

    @staticmethod
    def _extract_payload(result: Any) -> dict[str, Any] | None:
        """Pull the dict payload out of a pydantic-ai `RunResult`,
        tolerating the case where `result.output` is a BaseModel that
        wraps a dict (the way pydantic-ai materialises `dict`
        output_type on some providers).
        """
        if result is None:
            return None
        out = getattr(result, "output", None)
        if out is None:
            return None
        if isinstance(out, dict):
            return out
        # Some adapters wrap a dict in a one-field pydantic model.
        if hasattr(out, "model_dump"):
            dumped = out.model_dump()
            if isinstance(dumped, dict):
                return dumped
        # Last resort — `vars(out)` works for simple namespaces.
        try:
            return dict(vars(out))
        except TypeError:
            return None

    @staticmethod
    def _build_yaml_prompt(
        spec: "FormYamlSpec",
        text: str,
        *,
        feedback: str | None,
    ) -> str:
        """Build the runtime prompt for the YAML-driven extractor.

        The YAML's `spec.prompt` is the agent's `system_prompt` (see
        `build_extractor_agent`). The runtime prompt here is the user
        message: the released text + a one-line retry hint on the
        second attempt.
        """
        parts: list[str] = [f"Released text: {text!r}"]
        if feedback:
            parts.append(
                "\nYour previous response did not validate against the form's "
                "output_schema. Return ONLY a JSON object that satisfies the schema."
            )
        return "\n".join(parts)

    def _get_yaml_agent(
        self,
        session_id: str,
        spec: "FormYamlSpec",
    ) -> Agent[None, dict]:
        """Build (or reuse) the per-session YAML-driven agent."""
        cached = self._agents_by_session.get(session_id)
        if cached is not None:
            return cached
        agent = build_extractor_agent(spec)
        self._agents_by_session[session_id] = agent
        return agent

    async def _release_legacy(self, session_id: str, reason: ReleaseReason) -> None:
        """Legacy back-compat path: hard-coded outpatient_exam agent,
        broker-publish to `form_update.<sid>`, and `PersistentStore`
        for the audit log. Used when no YAML resolver is wired (tests).
        """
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

    # -------- YAML / legacy release paths --------

    async def _release(self, session_id: str, reason: ReleaseReason) -> None:
        if self._spec_resolver is not None and self._y_bridge_factory is not None:
            await self._release_yaml(session_id, reason)
        else:
            await self._release_legacy(session_id, reason)

    async def _release_yaml(self, session_id: str, reason: ReleaseReason) -> None:
        """YAML-driven path: build the agent from the resolved spec,
        run it, validate against the spec's JSON Schema, and write the
        result to the per-session Y.Doc via `YBridge.agent_update`.

        On schema validation failure: one retry with feedback
        appended to the prompt; on the second failure: log + skip.
        """
        buf = self._buffers.get(session_id)
        if buf is None or buf.is_empty:
            return
        segments = buf.release()
        text = " ".join(s.text.strip() for s in segments).strip()
        if not text:
            return

        spec = self._spec_resolver(session_id)  # type: ignore[misc]
        agent = self._get_yaml_agent(session_id, spec)

        # One prompt; on validation failure retry once with feedback.
        # On the second failure we skip silently — the audit log only
        # captures segments we actually tried to extract from.
        payload = await self._run_yaml_extraction(agent, spec, text)
        if payload is None:
            return
        non_empty = {k: v for k, v in payload.items() if v not in (None, "", [])}
        if not non_empty:
            logger.debug("YAML extractor produced empty payload for session={}", session_id)
            if self._persistent is not None:
                for seg in segments:
                    self._persistent.enqueue_transcript(seg)
            return

        # Write through the Y.Doc. The bridge enqueues its own
        # `form_update` audit event, so we do NOT also publish to the
        # broker (avoid duplicate FormUpdate events for one release).
        try:
            bridge = self._y_bridge_factory(session_id)  # type: ignore[misc]
        except Exception as exc:  # noqa: BLE001
            logger.exception(
                "y_bridge_factory raised for session={}: {!r}",
                session_id, exc,
            )
            return
        bridge.agent_update(non_empty, source_text=text)
        logger.info(
            "Y.Doc agent_update session={} reason={} keys={}",
            session_id, reason.value, sorted(non_empty.keys()),
        )
        # Persist released segments only — the bridge already enqueued
        # the form_update line.
        if self._persistent is not None:
            for seg in segments:
                self._persistent.enqueue_transcript(seg)
        self.record_activity(
            "form_updates_emitted",
            last_reason=reason.value,
            last_fields=sorted(non_empty.keys()),
        )

    async def _run_yaml_extraction(
        self,
        agent: Agent[None, dict],
        spec: "FormYamlSpec",
        text: str,
    ) -> dict[str, Any] | None:
        """Run the YAML agent; retry once on validation failure with
        a feedback line. Returns the validated dict, or None if both
        attempts failed (caller should skip + log).
        """
        prompt = self._build_yaml_prompt(spec, text, feedback=None)
        try:
            result = await agent.run(prompt)
            payload = self._extract_payload(result)
            if payload is not None:
                validate_against_output_schema(spec, payload)
                return payload
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "YAML extractor first attempt failed for spec={}: {!r}",
                spec.type, exc,
            )
            # fall through to retry with feedback

        # One retry with a feedback line so the model can self-correct.
        try:
            result = await agent.run(self._build_yaml_prompt(spec, text, feedback="retry"))
            payload = self._extract_payload(result)
            if payload is None:
                logger.warning(
                    "YAML extractor retry returned no payload for spec={}",
                    spec.type,
                )
                return None
            validate_against_output_schema(spec, payload)
            return payload
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "YAML extractor retry failed for spec={}: {!r} — skipping release",
                spec.type, exc,
            )
            return None

    @staticmethod
    def _extract_payload(result: Any) -> dict[str, Any] | None:
        """Pull the dict payload out of a pydantic-ai `RunResult`,
        tolerating the case where `result.output` is a BaseModel that
        wraps a dict (the way pydantic-ai materialises `dict`
        output_type on some providers).
        """
        if result is None:
            return None
        out = getattr(result, "output", None)
        if out is None:
            return None
        if isinstance(out, dict):
            return out
        # Some adapters wrap a dict in a one-field pydantic model.
        if hasattr(out, "model_dump"):
            dumped = out.model_dump()
            if isinstance(dumped, dict):
                return dumped
        # Last resort — `vars(out)` works for simple namespaces.
        try:
            return dict(vars(out))
        except TypeError:
            return None

    @staticmethod
    def _build_yaml_prompt(
        spec: "FormYamlSpec",
        text: str,
        *,
        feedback: str | None,
    ) -> str:
        """Build the runtime prompt for the YAML-driven extractor.

        The YAML's `spec.prompt` is the agent's `system_prompt` (see
        `build_extractor_agent`). The runtime prompt here is the user
        message: the released text + a one-line retry hint on the
        second attempt.
        """
        parts: list[str] = [f"Released text: {text!r}"]
        if feedback:
            parts.append(
                "\nYour previous response did not validate against the form's "
                "output_schema. Return ONLY a JSON object that satisfies the schema."
            )
        return "\n".join(parts)

    def _get_yaml_agent(
        self,
        session_id: str,
        spec: "FormYamlSpec",
    ) -> Agent[None, dict]:
        """Build (or reuse) the per-session YAML-driven agent."""
        cached = self._agents_by_session.get(session_id)
        if cached is not None:
            return cached
        agent = build_extractor_agent(spec)
        self._agents_by_session[session_id] = agent
        return agent

    async def _release_legacy(self, session_id: str, reason: ReleaseReason) -> None:
        """Legacy back-compat path: hard-coded outpatient_exam agent,
        broker-publish to `form_update.<sid>`, and `PersistentStore`
        for the audit log. Used when no YAML resolver is wired (tests).
        """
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
