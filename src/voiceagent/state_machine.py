"""Call state machine: IDLE -> LISTENING -> THINKING -> SPEAKING -> LISTENING (and ENDED from anywhere)."""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum


class CallState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    ENDED = "ended"


ALLOWED: dict[CallState, set[CallState]] = {
    CallState.IDLE: {CallState.LISTENING, CallState.SPEAKING, CallState.ENDED},
    CallState.LISTENING: {CallState.THINKING, CallState.SPEAKING, CallState.ENDED},
    # THINKING -> LISTENING on barge-in before any audio, or when a turn produces nothing to say
    CallState.THINKING: {CallState.SPEAKING, CallState.LISTENING, CallState.ENDED},
    CallState.SPEAKING: {CallState.LISTENING, CallState.THINKING, CallState.ENDED},
    CallState.ENDED: set(),
}


class InvalidTransition(RuntimeError):
    pass


class StateMachine:
    def __init__(self, on_change: Callable[[CallState, CallState], None] | None = None):
        self.state = CallState.IDLE
        self.on_change = on_change
        self.history: list[CallState] = [self.state]

    def to(self, new: CallState) -> bool:
        """Move to `new`. Returns False when already there; raises on a transition that is not allowed."""
        if new == self.state:
            return False
        if new not in ALLOWED[self.state]:
            raise InvalidTransition(f"{self.state} -> {new}")
        old, self.state = self.state, new
        self.history.append(new)
        if self.on_change:
            self.on_change(old, new)
        return True

    @property
    def ended(self) -> bool:
        return self.state == CallState.ENDED
