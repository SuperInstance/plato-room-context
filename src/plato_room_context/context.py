"""Contextual room awareness."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional

#: A room without activity for this long is considered quiet.
QUIET_AFTER_SECONDS = 300.0
#: Activity count above which a busy room is considered to be in a storm.
STORM_ACTIVITY_THRESHOLD = 20
#: Number of inhabitants a busy room needs before it counts as a storm.
STORM_INHABITANT_THRESHOLD = 3
#: Maximum number of signals kept per room.
MAX_SIGNALS = 100


class RoomState(Enum):
    ACTIVE = "active"
    QUIET = "quiet"
    EMPTY = "empty"
    STORM = "storm"


@dataclass
class ContextSignal:
    source: str
    signal_type: str
    data: dict
    timestamp: float = field(default_factory=time.time)


class RoomContext:
    """Tracks who is in a room and which signals have been raised.

    The clock is injectable so the time dependent state machine can be
    exercised deterministically.
    """

    def __init__(self, room_id: str, clock: Callable[[], float] = time.time):
        self.room_id = room_id
        self._clock = clock
        self._inhabitants: set[str] = set()
        self._signals: list[ContextSignal] = []
        self._state = RoomState.EMPTY
        self._activity_count = 0
        self._last_activity = self._now()

    def _now(self) -> float:
        return self._clock()

    def enter(self, agent: str) -> str:
        self._inhabitants.add(agent)
        self._activity_count += 1
        self._last_activity = self._now()
        self._update_state()
        return f"{agent} entered {self.room_id}"

    def leave(self, agent: str) -> str:
        self._inhabitants.discard(agent)
        self._activity_count += 1
        self._last_activity = self._now()
        self._update_state()
        return f"{agent} left {self.room_id}"

    def signal(
        self, source: str, signal_type: str, data: Optional[dict] = None
    ) -> ContextSignal:
        sig = ContextSignal(
            source=source,
            signal_type=signal_type,
            data=dict(data) if data else {},
            timestamp=self._now(),
        )
        self._signals.append(sig)
        self._activity_count += 1
        self._last_activity = self._now()
        if len(self._signals) > MAX_SIGNALS:
            self._signals = self._signals[-MAX_SIGNALS:]
        self._update_state()
        return sig

    def _update_state(self) -> None:
        if not self._inhabitants:
            self._state = RoomState.EMPTY
        elif self._now() - self._last_activity > QUIET_AFTER_SECONDS:
            self._state = RoomState.QUIET
        elif (
            self._activity_count > STORM_ACTIVITY_THRESHOLD
            and len(self._inhabitants) > STORM_INHABITANT_THRESHOLD
        ):
            self._state = RoomState.STORM
        else:
            self._state = RoomState.ACTIVE

    @property
    def inhabitants(self) -> list[str]:
        """Names of the agents currently in the room, in a stable order."""
        return sorted(self._inhabitants)

    @property
    def state(self) -> RoomState:
        """Current state, recomputed so a quiet room is noticed."""
        self._update_state()
        return self._state

    @property
    def stats(self) -> dict:
        return {
            "room": self.room_id,
            "inhabitants": len(self._inhabitants),
            "signals": len(self._signals),
            "state": self.state.value,
            "activity": self._activity_count,
        }
