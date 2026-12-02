"""Per-frame feature computation.

Hand-to-mouth proximity
-----------------------
The distance from the hand to the mouth, divided by the face width, so the
value does not depend on how far the person sits from the camera:

    d = min over hands, over reference points p of |p - mouth_center| / face_width

Reference points are the five fingertips and the palm center: a cigarette is
held between the fingers, and a lighter is held in the palm or fingertips.
``d = 0`` means a reference point is on the mouth; ``d = 1`` means one face
width away. With the default threshold of 0.6, a hand counts as "at the
mouth" when a fingertip or the palm center is within 0.6 face widths of it.

:class:`ProximityTracker` adds what a single frame cannot provide:

* **Smoothing:** median of the last few valid values, so one bad landmark
  frame does not flip the result.
* **Face memory:** a hand at the mouth can hide the face for a few frames.
  The last face is reused for up to ``face_memory_s`` seconds.
* **Hysteresis:** the hand enters "near" at ``threshold`` and leaves it only
  above ``threshold * hysteresis``, so values hovering around the threshold do
  not produce repeated approaches.

This module has no OpenCV or MediaPipe dependency: it works on the dataclasses
from :mod:`smoking_counter.landmarks` and is unit-testable without a camera.
"""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass

from smoking_counter.landmarks import FaceLandmarks, FrameLandmarks, HandLandmarks, Point

MIN_FACE_WIDTH_PX = 1.0


def hand_reference_points(hand: HandLandmarks) -> tuple[Point, ...]:
    """Points of a hand compared with the mouth: fingertips and palm center."""
    return (*hand.fingertips, hand.palm_center)


def hand_to_mouth_distance(
    hands: tuple[HandLandmarks, ...] | list[HandLandmarks], face: FaceLandmarks | None
) -> float | None:
    """Normalized distance from the nearest hand reference point to the mouth.

    Returns None when there is no hand, no face, or the face width is degenerate.
    """
    if not hands or face is None or face.width < MIN_FACE_WIDTH_PX:
        return None
    mouth = face.mouth_center
    nearest = min(p.distance(mouth) for hand in hands for p in hand_reference_points(hand))
    return nearest / face.width


@dataclass(frozen=True)
class ProximityFeature:
    """Hand-to-mouth proximity for one frame."""

    raw: float | None
    """This frame's normalized distance, or None if it could not be computed."""
    smoothed: float | None
    """Median of recent valid values, or None if there are none."""
    near: bool
    """True while the hand is considered at the mouth (with hysteresis)."""
    approach: bool
    """True only on the frame where ``near`` switches from False to True."""
    used_face_memory: bool
    """True when the face was missing and the remembered face was used."""
    face: FaceLandmarks | None = None
    """Face used for this frame: the detected face or the remembered one."""


class ProximityTracker:
    """Track hand-to-mouth proximity across frames.

    Args:
        threshold: Normalized distance at or below which the hand is near.
        window: Number of recent valid values in the median.
        hysteresis: Factor (>= 1) above ``threshold`` needed to leave "near".
        face_memory_s: How long the last seen face is reused when it is missing.
        max_gap_s: Values older than this are dropped from the window, so an
            old value is not mixed with a new one after a pause.
    """

    def __init__(
        self,
        threshold: float = 0.6,
        window: int = 3,
        hysteresis: float = 1.25,
        face_memory_s: float = 0.5,
        max_gap_s: float = 1.0,
    ) -> None:
        if threshold <= 0:
            raise ValueError("threshold must be > 0")
        if window < 1:
            raise ValueError("window must be >= 1")
        if hysteresis < 1:
            raise ValueError("hysteresis must be >= 1")
        if face_memory_s < 0 or max_gap_s <= 0:
            raise ValueError("face_memory_s must be >= 0 and max_gap_s > 0")
        self.threshold = threshold
        self.exit_threshold = threshold * hysteresis
        self.face_memory_s = face_memory_s
        self.max_gap_s = max_gap_s
        self._values: deque[tuple[float, float]] = deque(maxlen=window)
        self.reset()

    def reset(self) -> None:
        self._values.clear()
        self._near = False
        self._last_face: FaceLandmarks | None = None
        self._last_face_ts = 0.0

    @property
    def near(self) -> bool:
        return self._near

    def update(self, landmarks: FrameLandmarks) -> ProximityFeature:
        ts = landmarks.timestamp
        face = landmarks.face
        used_memory = False
        if face is not None:
            self._last_face, self._last_face_ts = face, ts
        elif (
            self._last_face is not None
            and landmarks.hands
            and 0 <= ts - self._last_face_ts <= self.face_memory_s
        ):
            face, used_memory = self._last_face, True

        raw = hand_to_mouth_distance(landmarks.hands, face)

        # Drop values that are too old to describe the current moment.
        while self._values and ts - self._values[0][0] > self.max_gap_s:
            self._values.popleft()
        if raw is not None:
            self._values.append((ts, raw))
        elif not landmarks.hands:
            # No hand at all: the hand has left, so forget the history.
            self._values.clear()

        smoothed = statistics.median(v for _, v in self._values) if self._values else None

        was_near = self._near
        if smoothed is None:
            self._near = False
        elif self._near:
            self._near = smoothed <= self.exit_threshold
        else:
            self._near = smoothed <= self.threshold
        return ProximityFeature(
            raw=raw,
            smoothed=smoothed,
            near=self._near,
            approach=self._near and not was_near,
            used_face_memory=used_memory,
            face=face,
        )
