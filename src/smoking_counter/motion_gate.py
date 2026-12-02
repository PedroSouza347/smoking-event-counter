"""Software motion gate.

Decides whether a frame contains enough motion to justify running the
expensive landmark inference. Long idle periods at the desk (reading, typing
with little movement) are skipped, which saves CPU.

Each frame is downscaled, converted to grayscale and blurred, then compared
with the scene using one of two methods:

* ``frame_diff``: absolute difference with the previous frame. Cheap and
  reacts immediately, but only sees change between consecutive frames.
* ``mog2``: OpenCV's MOG2 background subtractor. Learns the static scene and
  tolerates sensor noise and slow lighting changes better.

The changed-pixel mask is cleaned with a morphological opening (removes
isolated noise pixels), and the fraction of changed pixels is compared with
``threshold``. After motion stops, the gate stays open for ``hold_s`` seconds,
so a short pause in the middle of a gesture does not interrupt inference.

The gate is deliberately biased toward staying open: missing a lighting event
costs more than processing a few extra frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

METHODS = ("mog2", "frame_diff")

GATE_WIDTH = 160
"""Width in pixels of the downscaled frame used for motion analysis."""
DIFF_PIXEL_THRESHOLD = 25
"""Minimum gray-level change (0-255) for a pixel to count as changed (frame_diff)."""
MOG2_HISTORY = 500
MOG2_VAR_THRESHOLD = 25.0


@dataclass(frozen=True)
class GateResult:
    """Outcome of :meth:`MotionGate.update` for one frame."""

    is_open: bool
    """True when inference should run on this frame."""
    motion: bool
    """True when this frame itself exceeded the motion threshold."""
    motion_ratio: float
    """Fraction (0..1) of changed pixels after noise removal."""
    warming_up: bool
    """True while the background model is still being learned (gate kept open)."""


def changed_fraction(mask: np.ndarray) -> float:
    """Return the fraction of non-zero pixels in a binary mask."""
    if mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask)) / float(mask.size)


class MotionGate:
    """Decide per frame whether to run landmark inference.

    Args:
        method: ``"mog2"`` or ``"frame_diff"``.
        threshold: Fraction of changed pixels (0..1) that counts as motion.
        hold_s: Seconds the gate stays open after the last motion.
        warmup_frames: Frames used to learn the scene. The gate is open during
            warm-up.
        width: Width of the downscaled analysis frame.
    """

    def __init__(
        self,
        method: str = "mog2",
        threshold: float = 0.01,
        hold_s: float = 1.0,
        warmup_frames: int = 10,
        width: int = GATE_WIDTH,
    ) -> None:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if hold_s < 0 or warmup_frames < 0 or width <= 0:
            raise ValueError("hold_s and warmup_frames must be >= 0, width > 0")
        self.method = method
        self.threshold = threshold
        self.hold_s = hold_s
        self.warmup_frames = warmup_frames
        self.width = width
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.reset()

    def reset(self) -> None:
        """Forget the learned scene, for example after a stream reconnect."""
        self._frames = 0
        self._previous: np.ndarray | None = None
        self._last_motion_ts: float | None = None
        self._mog2 = (
            cv2.createBackgroundSubtractorMOG2(
                history=MOG2_HISTORY, varThreshold=MOG2_VAR_THRESHOLD, detectShadows=False
            )
            if self.method == "mog2"
            else None
        )

    def update(self, image: np.ndarray, timestamp: float) -> GateResult:
        """Feed one BGR (or grayscale) frame and return the gate decision.

        Args:
            image: Frame as delivered by the capture module.
            timestamp: Frame time in seconds (monotonic or video position).
        """
        small = self._preprocess(image)
        mask = self._motion_mask(small)
        ratio = changed_fraction(mask)
        self._frames += 1

        warming_up = self._frames <= self.warmup_frames
        motion = not warming_up and ratio >= self.threshold
        if motion or warming_up:
            self._last_motion_ts = timestamp

        held = self._last_motion_ts is not None and timestamp - self._last_motion_ts <= self.hold_s
        return GateResult(
            is_open=warming_up or motion or held,
            motion=motion,
            motion_ratio=ratio,
            warming_up=warming_up,
        )

    # ------------------------------------------------------------------ internals

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height = max(1, round(gray.shape[0] * self.width / gray.shape[1]))
        small = cv2.resize(gray, (self.width, height), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (5, 5), 0)

    def _motion_mask(self, small: np.ndarray) -> np.ndarray:
        if self._mog2 is not None:
            mask = self._mog2.apply(small)
        else:
            if self._previous is None or self._previous.shape != small.shape:
                self._previous = small
                return np.zeros_like(small)
            diff = cv2.absdiff(small, self._previous)
            self._previous = small
            _, mask = cv2.threshold(diff, DIFF_PIXEL_THRESHOLD, 255, cv2.THRESH_BINARY)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)


class InferenceScheduler:
    """Decide whether landmark inference runs on a frame.

    Inference runs when the motion gate is open, and also for ``hold_s``
    seconds after a target (a hand near the face) was last seen. The second
    rule matters because a hand held still at the mouth, the key moment of a
    lighting action, produces almost no pixel change and would otherwise close
    the gate exactly when detection is needed. Hands resting on the keyboard
    are not a target, so idle CPU savings are kept while typing.

    Args:
        hold_s: Seconds inference keeps running after the target was last seen.
        always: Run inference on every frame (for measuring the gate's savings).
    """

    def __init__(self, hold_s: float = 1.0, always: bool = False) -> None:
        if hold_s < 0:
            raise ValueError("hold_s must be >= 0")
        self.hold_s = hold_s
        self.always = always
        self._target_ts: float | None = None

    def should_infer(self, gate_open: bool, timestamp: float) -> bool:
        return self.always or gate_open or self.target_held(timestamp)

    def target_held(self, timestamp: float) -> bool:
        """True while the last target sighting is within ``hold_s``."""
        return self._target_ts is not None and 0 <= timestamp - self._target_ts <= self.hold_s

    def observe(self, target_visible: bool, timestamp: float) -> None:
        """Report the result of an inference run on the frame at ``timestamp``."""
        if target_visible:
            self._target_ts = timestamp

    def reset(self) -> None:
        self._target_ts = None
