"""Multi-tier memory store (in-process).

In production this would be Redis for tiers 1+2 and a vector DB for tier 3.
For the POC we keep everything in process with an async lock to keep the
interface clean for when we swap the backend.

Concurrency note: this is a single-process store. If you run multiple
scribe replicas you'll need a real shared store.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import Iterable

from src.config import settings
from src.logger import logger
from src.memory.models import (
    LongTermFact,
    MemorySnapshot,
    MidTermSummary,
    ShortTermTurn,
)
from src.schemas.transcript import TranscriptSegment

# Long-term KB — placeholder for the POC. In production, RAG over the
# customer's knowledge base (clinical protocols, past visits, etc).
_STATIC_LONG_TERM: list[LongTermFact] = [
    LongTermFact(
        id="protocol.chest_pain.initial",
        title="Chest pain initial workup",
        body=(
            "For acute chest pain: obtain 12-lead ECG within 10 min, troponin, "
            "BMP, CBC. Consider aspirin 162-325 mg PO. Risk-stratify with HEART score."
        ),
    ),
    LongTermFact(
        id="protocol.diabetic.followup",
        title="Type 2 diabetes follow-up",
        body=(
            "Check A1c every 3-6 months; target <7% for most adults. Annual "
            "lipid panel, urine microalbumin, dilated eye exam, monofilament foot exam."
        ),
    ),
    LongTermFact(
        id="billing.em.common",
        title="Common E/M codes (2024)",
        body=(
            "99213: Established, low complexity (20-29 min). "
            "99214: Established, moderate complexity (30-39 min). "
            "99203: New, low complexity (30-44 min)."
        ),
    ),
]


class MemoryStore:
    """Three-tier in-process memory. One instance per process."""

    def __init__(
        self,
        short_term_capacity: int | None = None,
        summarize_every_n_turns: int | None = None,
        long_term: Iterable[LongTermFact] | None = None,
    ) -> None:
        self._short_capacity = short_term_capacity or settings.memory.SHORT_TERM_TURNS
        self._summarize_every = summarize_every_n_turns or settings.memory.SUMMARIZE_EVERY_N_TURNS
        self._short: dict[str, deque[ShortTermTurn]] = defaultdict(
            lambda: deque(maxlen=self._short_capacity)
        )
        self._mid: dict[str, list[MidTermSummary]] = defaultdict(list)
        self._turn_counter: dict[str, int] = defaultdict(int)
        self._last_summarized_at: dict[str, int] = defaultdict(int)
        # Per-session in-flight flag for the summarization trigger.
        # Prevents the context worker from re-firing the trigger on
        # every final segment while a previous Gemini call is still
        # in flight (or stuck retrying) — see `try_claim_summarize` /
        # `release_summarize` below.
        self._in_flight_summarize: dict[str, bool] = defaultdict(bool)
        self._long: list[LongTermFact] = list(long_term) if long_term is not None else list(_STATIC_LONG_TERM)
        self._lock = asyncio.Lock()

    # -------- writes --------

    async def append_transcript(self, seg: TranscriptSegment) -> int:
        """Append a broker-published transcript turn to short-term memory.

        Every message on `topic_transcript.*` is a final stitched
        turn (the `SpeakerTurnBuffer` is the sole broker publisher
        and emits exactly once per speaker window on `kind="final"`
        or session-end flush). Broker-published segments arrive with
        `kind=None` — that is the contract; we do NOT filter on
        `kind` here. The pre-refactor implementation filtered on
        `seg.kind == "final"`, which silently dropped every
        broker-path segment after the buffer refactor and starved
        the Memory tab.

        Returns the new per-session turn counter. Callers can use
        this to decide whether to trigger summarization.
        """
        turn = ShortTermTurn(
            session_id=seg.session_id,
            speaker=seg.speaker,
            speaker_role=seg.speaker_role,
            text=seg.text,
            end_ms=seg.end_ms,
        )
        async with self._lock:
            self._short[seg.session_id].append(turn)
            self._turn_counter[seg.session_id] += 1
            return self._turn_counter[seg.session_id]

    async def write_summary(self, summary: MidTermSummary) -> None:
        async with self._lock:
            self._mid[summary.session_id].append(summary)
            logger.debug(
                "Wrote mid-term summary session={} covers_until_ms={}",
                summary.session_id,
                summary.covers_until_ms,
            )

    def should_summarize(self, session_id: str) -> bool:
        """Returns True if the session has accumulated N new turns since
        the last summarization. Idempotent — calling twice in a row
        without new turns returns False on the second call.

        Also returns False while a summarization trigger is already
        in flight for this session — see `try_claim_summarize`.
        """
        if self._in_flight_summarize.get(session_id, False):
            return False
        count = self._turn_counter[session_id]
        last = self._last_summarized_at[session_id]
        if count == 0 or count == last:
            return False
        return (count - last) >= self._summarize_every

    async def try_claim_summarize(self, session_id: str) -> bool:
        """Atomically mark a summarization trigger as in-flight.

        Returns True if the caller successfully claimed the trigger
        (no other coroutine holds it), in which case the caller should
        publish the control message. Returns False if a trigger is
        already in flight — the caller should skip publishing.

        The flag is cleared on success by `mark_summarized` and on
        failure by `release_summarize`.
        """
        async with self._lock:
            if self._in_flight_summarize.get(session_id, False):
                return False
            self._in_flight_summarize[session_id] = True
            return True

    async def mark_summarized(self, session_id: str) -> None:
        """Mark that summarization was triggered for the current count.
        Prevents repeated triggers until more turns come in. Clears
        the in-flight flag so the next batch can fire."""
        async with self._lock:
            self._last_summarized_at[session_id] = self._turn_counter[session_id]
            self._in_flight_summarize[session_id] = False

    async def release_summarize(self, session_id: str) -> None:
        """Release the in-flight flag after a failed summarization so
        the next turn can retry the trigger."""
        async with self._lock:
            self._in_flight_summarize[session_id] = False

    # -------- reads --------

    async def snapshot(self, session_id: str, *, long_term_top_k: int = 3) -> MemorySnapshot:
        async with self._lock:
            return MemorySnapshot(
                session_id=session_id,
                short_term=list(self._short[session_id]),
                mid_term=list(self._mid[session_id]),
                long_term=self._long[:long_term_top_k],
            )

    async def long_term_search(self, query: str, *, top_k: int = 3) -> list[LongTermFact]:
        """Naive keyword overlap for the POC. Replace with vector search at scale."""
        q = query.lower()
        scored: list[tuple[int, LongTermFact]] = []
        for fact in self._long:
            hits = sum(1 for tok in q.split() if tok and tok in fact.body.lower())
            if hits:
                scored.append((hits, fact))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [fact for _, fact in scored[:top_k]]

    # -------- admin --------

    async def clear_session(self, session_id: str) -> None:
        async with self._lock:
            self._short.pop(session_id, None)
            self._mid.pop(session_id, None)
            self._turn_counter.pop(session_id, None)
            self._last_summarized_at.pop(session_id, None)
            self._in_flight_summarize.pop(session_id, None)
        logger.info("Cleared memory for session={}", session_id)
