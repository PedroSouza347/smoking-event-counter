"""Lighting-event state machine.

Combines per-frame features into discrete lighting events using a time
window, debouncing and a cooldown, so that one lighting action produces
exactly one event.

Signals
-------
Each analyzed frame gives a :class:`FrameSignals`: the smoothed
hand-to-mouth distance (in face widths, or None) and whether a flame was
found near the hand or mouth.

* **Hand near:** ``hand_distance <= max_hand_distance``. This is looser than
  the "hand at mouth" threshold of the proximity feature (0.6), because the
  hand that holds the lighter sits below the cigarette tip: live trials
  measured 0.2 to 0.8 face widths while lighting.
* **Flame run:** flame frames whose gaps are at most ``max_flame_gap_s``.
  A flame detector misses some frames of a real flame, so short gaps do not
  break the run; a longer gap starts a new run.

Rule
----
An event is emitted when a flame run has at least ``min_flame_frames``
frames (debouncing: a single-frame spike never counts) **and** the hand was
near the mouth within ``event_window_s`` of that run, before or during it.
After an event, nothing is counted for ``cooldown_s`` seconds.

States
------
``IDLE``
    No recent hand or flame.
``HAND_NEAR``
    The hand was near the mouth within the event window, no flame yet.
``CANDIDATE``
    A flame run is in progress but not confirmed yet (too short, or no hand
    near the mouth in the window).
``COOLDOWN``
    An event was just emitted; signals are ignored until the cooldown ends.

The machine is pure Python with no I/O. Time comes only from the
timestamps passed in, so tests are deterministic.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass


class State(enum.Enum):
    IDLE = "idle"
    HAND_NEAR = "hand_near"
    CANDIDATE = "candidate"
    COOLDOWN = "cooldown"


@dataclass(frozen=True)
class FrameSignals:
    """Per-frame inputs of the state machine."""

    timestamp: float
    """Frame time in seconds (any clock, but monotonic)."""
    hand_distance: float | None = None
    """Smoothed hand-to-mouth distance in face widths, or None."""
    flame: bool = False
    """True when a flame was detected near the hand or mouth."""
    flame_confidence: float = 0.0
    """Confidence of the flame detection, 0 to 1."""


@dataclass(frozen=True)
class LightingEvent:
    """One detected lighting action."""

    timestamp: float
    """Time the event was confirmed."""
    started_at: float
    """Earliest supporting signal: the first near-hand or flame frame."""
    confidence: float
    """Heuristic score in [0, 1] from flame confidence, flame frames and hand distance."""
    flame_frames: int
    """Flame frames in the run that confirmed the event."""
    max_flame_confidence: float
    min_hand_distance: float
    """Smallest hand-to-mouth distance in the event window, in face widths."""


@dataclass
class _FlameRun:
    start: float
    last: float
    frames: int
    max_confidence: float


class LightingEventFSM:
    """Turn per-frame signals into lighting events.

    Args:
        event_window_s: Maximum time between the hand near the mouth and the flame.
        cooldown_s: Time after an event during which no new event is counted.
        min_flame_frames: Flame frames needed in a run (debouncing).
        max_flame_gap_s: Longest gap between flame frames of the same run.
        max_hand_distance: Hand-to-mouth distance (face widths) that counts as near.
    """

    def __init__(
        self,
        event_window_s: float = 3.0,
        cooldown_s: float = 60.0,
        min_flame_frames: int = 3,
        max_flame_gap_s: float = 0.5,
        max_hand_distance: float = 1.0,
    ) -> None:
        if event_window_s <= 0:
            raise ValueError("event_window_s must be > 0")
        if cooldown_s < 0:
            raise ValueError("cooldown_s must be >= 0")
        if min_flame_frames < 1:
            raise ValueError("min_flame_frames must be >= 1")
        if max_flame_gap_s <= 0:
            raise ValueError("max_flame_gap_s must be > 0")
        if max_hand_distance <= 0:
            raise ValueError("max_hand_distance must be > 0")
        self.event_window_s = event_window_s
        self.cooldown_s = cooldown_s
        self.min_flame_frames = min_flame_frames
        self.max_flame_gap_s = max_flame_gap_s
        self.max_hand_distance = max_hand_distance
        self.reset()

    def reset(self) -> None:
        """Forget all signals (the cooldown of a past event too)."""
        self._state = State.IDLE
        self._run: _FlameRun | None = None
        self._last_near: float | None = None
        self._first_near: float | None = None
        self._min_distance: float | None = None
        self._cooldown_until: float | None = None
        self.events_emitted = 0

    @property
    def state(self) -> State:
        return self._state

    def update(self, signals: FrameSignals) -> LightingEvent | None:
        """Feed one frame. Returns an event on the frame that confirms it."""
        now = signals.timestamp
        if self._cooldown_until is not None:
            if now < self._cooldown_until:
                self._state = State.COOLDOWN
                return None
            self._cooldown_until = None

        self._expire(now)

        d = signals.hand_distance
        if d is not None and d <= self.max_hand_distance:
            if self._last_near is None:
                self._first_near = now
            self._last_near = now
            self._min_distance = d if self._min_distance is None else min(self._min_distance, d)

        if signals.flame:
            run = self._run
            if run is None or now - run.last > self.max_flame_gap_s:
                self._run = _FlameRun(now, now, 1, signals.flame_confidence)
            else:
                run.last = now
                run.frames += 1
                run.max_confidence = max(run.max_confidence, signals.flame_confidence)

        event = self._check(now)
        if event is not None:
            self._start_cooldown(now)
            return event
        self._state = self._idle_state()
        return None

    def _expire(self, now: float) -> None:
        """Drop signals that are too old to be combined with new ones."""
        if self._last_near is not None and now - self._last_near > self.event_window_s:
            self._last_near = self._first_near = self._min_distance = None
        run = self._run
        if run is not None:
            ended = now - run.last > self.max_flame_gap_s
            # A run that ended too short can never be confirmed: a new flame
            # starts a new run. A long enough run waits for the hand.
            if (ended and run.frames < self.min_flame_frames) or (
                now - run.last > self.event_window_s
            ):
                self._run = None

    def _check(self, now: float) -> LightingEvent | None:
        run, near = self._run, self._last_near
        if run is None or near is None or run.frames < self.min_flame_frames:
            return None
        # The hand must be near within the window around the flame run.
        if not run.start - self.event_window_s <= near <= run.last + self.event_window_s:
            return None
        assert self._first_near is not None and self._min_distance is not None
        return LightingEvent(
            timestamp=now,
            started_at=min(run.start, self._first_near),
            confidence=self._confidence(run, self._min_distance),
            flame_frames=run.frames,
            max_flame_confidence=run.max_confidence,
            min_hand_distance=self._min_distance,
        )

    def _confidence(self, run: _FlameRun, min_distance: float) -> float:
        """Mean of flame confidence, run length and hand closeness, each in [0, 1]."""
        frames = min(1.0, run.frames / (2 * self.min_flame_frames))
        closeness = max(0.0, 1.0 - min_distance / self.max_hand_distance)
        return round((run.max_confidence + frames + closeness) / 3, 3)

    def _start_cooldown(self, now: float) -> None:
        self.events_emitted += 1
        self._run = None
        self._last_near = self._first_near = self._min_distance = None
        if self.cooldown_s > 0:
            self._cooldown_until = now + self.cooldown_s
            self._state = State.COOLDOWN
        else:
            self._state = State.IDLE

    def _idle_state(self) -> State:
        if self._run is not None:
            return State.CANDIDATE
        if self._last_near is not None:
            return State.HAND_NEAR
        return State.IDLE
