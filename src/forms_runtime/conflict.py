"""Per-field provenance tracker for 3-way merge conflict detection.

The Y.Doc is conflict-free at the data level (Yjs handles merges). The
'conflict' we surface is semantic: a field was touched by both the
agent and the user with different values. The UI shows both side by
side and the user picks one. Resolving the field clears the marker.

The detector is a tiny in-memory dict keyed by field name. Tests can
exercise it directly without spinning up a Y.Doc.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

Author = Literal["agent", "user"]


@dataclass
class ConflictInfo:
    field: str
    agent_value: object
    user_value: object
    agent_ts: float
    user_ts: float


@dataclass
class _Provenance:
    author: Author
    value: object
    ts: float


class ConflictDetector:
    def __init__(self) -> None:
        self._prov: dict[str, _Provenance] = {}
        self._conflicts: dict[str, ConflictInfo] = {}

    def has_conflict(self, field: str) -> bool:
        return field in self._conflicts

    def conflicts_snapshot(self) -> list[ConflictInfo]:
        return list(self._conflicts.values())

    def record(self, field: str, value: object, *, author: Author) -> ConflictInfo | None:
        """Record a write. Returns a `ConflictInfo` if this is a
        cross-author divergent write, else None."""
        now = time.time()
        prev = self._prov.get(field)
        # The write happens; update provenance.
        self._prov[field] = _Provenance(author=author, value=value, ts=now)

        if prev is None:
            # First write — no conflict possible.
            self._conflicts.pop(field, None)
            return None

        if prev.author == author:
            # Same author overwriting themselves — never a conflict.
            self._conflicts.pop(field, None)
            return None

        # Cross-author write.
        if prev.value == value:
            # User retype with the same value — not a conflict.
            self._conflicts.pop(field, None)
            return None

        # Cross-author, divergent values → conflict.
        if author == "agent":
            agent_value, agent_ts = value, now
            user_value, user_ts = prev.value, prev.ts
        else:
            agent_value, agent_ts = prev.value, prev.ts
            user_value, user_ts = value, now
        info = ConflictInfo(
            field=field,
            agent_value=agent_value,
            user_value=user_value,
            agent_ts=agent_ts,
            user_ts=user_ts,
        )
        self._conflicts[field] = info
        return info

    def resolve(self, field: str, *, chosen_by: Author, chosen_value: object) -> None:
        """Mark the field as resolved. The chosen_value becomes the
        new provenance; subsequent writes are 'same-author'."""
        self._prov[field] = _Provenance(author=chosen_by, value=chosen_value, ts=time.time())
        self._conflicts.pop(field, None)
