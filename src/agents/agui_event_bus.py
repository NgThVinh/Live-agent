"""Per-session bridge from pubsub events to AG-UI events.

Subscribes to `form_update.<sid>` and `insight.<sid>` (today's pubsub
topics), translates each incoming message into an AG-UI run cycle
(RUN_STARTED → STATE_SNAPSHOT [+ CUSTOM for insights] → RUN_FINISHED),
and fans the events out to one queue per SSE subscriber.

State reconstruction on cold start: reads the JSONL audit log via
`read_session_with_offsets` and replays the events into AG-UI events.
The last emitted offset becomes the resume token.

Not threadsafe — call from one event loop.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from src.agents.agui_events import (
    CustomEvent,
    RunFinishedEvent,
    RunStartedEvent,
    StateSnapshotEvent,
)
from src.agents.app_state import AppState, UIComponent
from src.agents.form_registry import FormSpec
from src.logger import logger
from src.pubsub import (
    MessageBroker,
    Subscription,
    topic_form_update,
    topic_insight,
)
from src.schemas.form_update import FormUpdate
from src.schemas.insights import CopilotInsight

if TYPE_CHECKING:
    from src.persistence.store import PersistentStore


def _insight_to_component(insight: CopilotInsight, comp_id: str) -> UIComponent:
    return UIComponent(
        id=comp_id,
        surface="workspace",
        type="insight_card",
        title=insight.title,
        status="active",
        props={
            "title": insight.title,
            "urgency": insight.urgency.value,
            "body": insight.body,
            "rationale": insight.rationale,
            "source": insight.source.model_dump(mode="json") if insight.source else None,
        },
        version=1,
    )


def _form_to_component(form_type: str, fields: dict[str, Any]) -> UIComponent:
    return UIComponent(
        id="form",
        surface="workspace",
        type=form_type,
        title="Outpatient Examination" if form_type == "form.outpatient_exam" else form_type,
        status="streaming",
        props={"fields": fields},
        version=1,
    )


class AGUISubscription:
    """One SSE client's fan-out queue. Use as async context manager.

    Subscriptions are registered with the bus in `__init__` (so
    `await sub.ready.wait()` followed by an immediate `publish` is
    safe). `__aenter__` is a no-op for registration; `__aexit__` is
    the only way to deregister. To avoid leaks, downstream tasks
    should `await sub.__aexit__(None, None, None)` (or use
    `async with sub:`) once done.
    """

    def __init__(self, bus: "AGUIEventBus") -> None:
        self._bus = bus
        self._queue: asyncio.Queue = asyncio.Queue()
        self._closed = False
        self.ready = asyncio.Event()
        # The subscription's queue is ready as soon as it's constructed,
        # and the bus registers the subscription immediately so callers
        # can `await sub.ready.wait()` then publish without losing the
        # first event. `__aenter__` becomes a no-op for registration.
        self.ready.set()
        self._bus._register(self)

    async def __aenter__(self) -> "AGUISubscription":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self._bus._unregister(self)
        self._closed = True

    async def get(self, timeout: float | None = None) -> Any:
        if timeout is None:
            return await self._queue.get()
        return await asyncio.wait_for(self._queue.get(), timeout=timeout)


class AGUIEventBus:
    """Per-session bridge. Owned by WorkerManager.

    Broadcast invariant:
        The replay paths (`replay_from_offset` and the constructor-time
        `_reconstruct_from_jsonl`) MUST be invoked BEFORE any
        `subscribe()`-ing SSE handler begins consuming. Both paths
        internally call `_apply_form_update` / `_apply_insight` which
        fan out to live subscribers via `_broadcast`. If a live
        subscriber were registered first, it would receive replay
        events on top of the post-replay STATE_SNAPSHOT, double-
        delivering state.

        The SSE handler in `api/v1/agent_sse.py` already orders these
        correctly: it iterates `replay_from_offset` first and only
        then calls `subscribe()` for the live tail. Keep that order.
    """

    def __init__(
        self,
        *,
        session_id: str,
        broker: MessageBroker,
        persistent_store: "PersistentStore",
        form_spec: FormSpec,
    ) -> None:
        self._session_id = session_id
        self._broker = broker
        self._persistent = persistent_store
        self._form_spec = form_spec
        self._state = AppState()
        self._form_component: UIComponent | None = None
        self._insight_components: dict[str, UIComponent] = {}
        self._form_version = 0
        self._last_offset: str | None = None
        self._subs: list[AGUISubscription] = []
        self._form_sub: Subscription | None = None
        self._insight_sub: Subscription | None = None

    # -------- lifecycle --------

    async def start(self) -> None:
        self._form_sub = self._broker.subscribe(topic_form_update(self._session_id))
        self._insight_sub = self._broker.subscribe(topic_insight(self._session_id))
        # Drain in background tasks.
        self._form_drain_task = asyncio.create_task(self._drain_form(), name=f"agui-form:{self._session_id}")
        self._insight_drain_task = asyncio.create_task(self._drain_insight(), name=f"agui-insight:{self._session_id}")
        # Reconstruct state from JSONL.
        await self._reconstruct_from_jsonl()

    async def stop(self) -> None:
        for sub in list(self._subs):
            await sub.__aexit__(None, None, None)
        self._subs.clear()
        if self._form_sub is not None:
            await self._form_sub.__aexit__(None, None, None)
            self._form_sub = None
        if self._insight_sub is not None:
            await self._insight_sub.__aexit__(None, None, None)
            self._insight_sub = None
        for t in (getattr(self, "_form_drain_task", None), getattr(self, "_insight_drain_task", None)):
            if t is not None and not t.done():
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass

    # -------- public API --------

    @property
    def state(self) -> AppState:
        return self._state

    @property
    def last_event_offset(self) -> str | None:
        return self._last_offset

    def subscribe(self) -> AGUISubscription:
        return AGUISubscription(self)

    async def replay_from_offset(self, after: str | None) -> AsyncIterator[Any]:
        """Re-emit AG-UI events reconstructed from JSONL.

        If `after` is the current tail offset, yields nothing.
        If `after` is None, yields the full replay.
        """
        current = (
            self._parse_offset(self._last_offset) if self._last_offset is not None else None
        )
        try:
            stream = self._persistent.read_session_with_offsets(self._session_id)
        except FileNotFoundError:
            return
        async for offset, ev in stream:
            line = self._parse_offset(offset)
            if after is not None and line <= self._parse_offset(after):
                continue
            if current is not None and line > current:
                break
            agui_events = self._persistent_event_to_agui(ev)
            for ae in agui_events:
                yield ae

    # -------- internal --------

    def _register(self, sub: AGUISubscription) -> None:
        self._subs.append(sub)

    def _unregister(self, sub: AGUISubscription) -> None:
        if sub in self._subs:
            self._subs.remove(sub)

    def _broadcast(self, event: Any) -> None:
        for sub in self._subs:
            if not sub._closed:
                sub._queue.put_nowait(event)

    def _emit_run_cycle(self, *, custom: CustomEvent | None = None) -> None:
        run_id = f"r-{uuid.uuid4().hex[:8]}"
        self._broadcast(RunStartedEvent(run_id=run_id))
        if custom is not None:
            self._broadcast(custom)
        self._state = AppState(ui=self._state.ui)  # copy
        self._state.ui = self._state.ui.model_copy(deep=True)
        # Re-bake components list from internal state.
        comps: list[UIComponent] = []
        if self._form_component is not None:
            comps.append(self._form_component)
        comps.extend(self._insight_components.values())
        self._state.ui.components = comps
        self._broadcast(StateSnapshotEvent(snapshot=self._state.model_dump(mode="json")))
        self._broadcast(RunFinishedEvent(run_id=run_id))

    async def _drain_form(self) -> None:
        assert self._form_sub is not None
        try:
            async with self._form_sub as sub:
                while True:
                    msg = await sub.get()
                    if not isinstance(msg, FormUpdate):
                        continue
                    self._apply_form_update(msg)
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("AGUIEventBus form drain crashed for {}", self._session_id)

    async def _drain_insight(self) -> None:
        assert self._insight_sub is not None
        try:
            async with self._insight_sub as sub:
                while True:
                    msg = await sub.get()
                    if not isinstance(msg, CopilotInsight):
                        continue
                    self._apply_insight(msg)
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("AGUIEventBus insight drain crashed for {}", self._session_id)

    def _apply_form_update(self, update: FormUpdate) -> None:
        # Filter to allowed fields only.
        allowed = set(self._form_spec.fields)
        new_fields: dict[str, Any] = dict(
            self._form_component.props["fields"] if self._form_component else {}
        )
        for k, v in update.fields.items():
            if k not in allowed:
                logger.warning(
                    "AGUIEventBus dropping unknown field {} for session={}",
                    k, self._session_id,
                )
                continue
            new_fields[k] = v
        # Note: the bus does NOT persist FormUpdate. The FormExtractionWorker
        # already wrote the (unfiltered) update to JSONL when it published.
        # We deliberately avoid re-enqueueing the filtered version here, both
        # to avoid a duplicate JSONL line per FormUpdate and because the bus
        # subscribes to `form_update.<sid>` lazily (per-session) — any
        # FormUpdate the worker publishes before the bus subscribes is still
        # captured by the worker's enqueue. The bus's job is to derive the
        # in-memory AppState (filtered) and broadcast the AG-UI run cycle.
        self._form_version += 1
        self._form_component = _form_to_component(self._form_spec.type, new_fields)
        self._form_component.version = self._form_version
        self._emit_run_cycle()

    def _apply_insight(self, insight: CopilotInsight) -> None:
        # Same `id` is used for updates — derive from title (stable for
        # the same insight within a session). For the POC, hash the title.
        comp_id = f"insight-{abs(hash(insight.title)) & 0xfffffff:08x}"
        existing = self._insight_components.get(comp_id)
        if existing is None:
            comp = _insight_to_component(insight, comp_id)
        else:
            comp = _insight_to_component(insight, comp_id)
            comp.version = existing.version + 1
        self._insight_components[comp_id] = comp
        op = "render" if existing is None else "update"
        custom = CustomEvent(
            name="genui",
            value={
                "op": op,
                "id": comp_id,
                "surface": "workspace",
                "type": "insight_card",
                "title": comp.title,
                "props": comp.props,
            },
        )
        self._emit_run_cycle(custom=custom)

    async def _reconstruct_from_jsonl(self) -> None:
        """Replay JSONL into the in-memory state without broadcasting."""
        stream = self._persistent.read_session_with_offsets(self._session_id)
        try:
            async for offset, ev in stream:
                self._last_offset = offset
                if ev.kind == "form_update" and ev.form_update is not None:
                    self._apply_form_update(ev.form_update)
                    # But suppress broadcasting — we're reconstructing.
                    # Easiest: temporarily empty subs.
                elif ev.kind == "insight":
                    # We don't currently persist CopilotInsight to JSONL, so this branch is empty.
                    pass
        except FileNotFoundError:
            # Persistent store dir does not exist yet (e.g. tests that
            # don't call `store.start()`). Treat as no history.
            return
        # Rebuild state once at the end.
        comps: list[UIComponent] = []
        if self._form_component is not None:
            comps.append(self._form_component)
        comps.extend(self._insight_components.values())
        self._state = AppState(ui={"components": [c.model_dump(mode="json") for c in comps]})  # type: ignore[arg-type]

    def _persistent_event_to_agui(self, ev: Any) -> list[Any]:
        # Used by replay_from_offset. For simplicity we don't materialize
        # full run cycles — just STATE_SNAPSHOT. The SSE handler interprets
        # a STATE_SNAPSHOT-only stream as "replay; client replaces local state".
        if ev.kind == "form_update" and ev.form_update is not None:
            self._apply_form_update(ev.form_update)
            return [StateSnapshotEvent(snapshot=self._state.model_dump(mode="json"))]
        return []

    @staticmethod
    def _parse_offset(offset: str) -> tuple[str, str, int]:
        # Offset format: <YYYY-MM-DD>/<session_id>/<line_no>
        # session_id identifies the file the line came from; comparisons
        # only need (date, line_no) for ordering.
        date, _sid, line = offset.split("/")
        return date, _sid, int(line)
