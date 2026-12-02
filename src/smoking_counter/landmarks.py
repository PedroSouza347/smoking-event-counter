"""Hand and face landmark extraction.

Wraps MediaPipe Tasks (Hand Landmarker and Face Landmarker) and returns
results in plain dataclasses with pixel coordinates. This is the only module
that imports MediaPipe: downstream modules (features, flame, event state
machine) depend on the types defined here, not on the library.

Models are loaded once and reused across frames. They run in MediaPipe's
VIDEO mode, which tracks hands and face between consecutive frames and is
faster than detecting from scratch on every frame.

Model files are not bundled with MediaPipe; see :mod:`smoking_counter.models`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Hand landmark indices (MediaPipe Hands topology).
WRIST = 0
FINGERTIPS = (4, 8, 12, 16, 20)  # thumb, index, middle, ring, pinky
PALM = (0, 5, 9, 13, 17)  # wrist and the four finger bases (MCP joints)
NUM_HAND_LANDMARKS = 21

# Face Mesh landmark indices used here.
UPPER_LIP = 13  # inner upper lip, center
LOWER_LIP = 14  # inner lower lip, center
MOUTH_LEFT = 61  # mouth corner on the image left
MOUTH_RIGHT = 291  # mouth corner on the image right
FACE_LEFT = 234  # face edge at cheek level, image left
FACE_RIGHT = 454  # face edge at cheek level, image right
MIN_FACE_LANDMARKS = 455

NEAR_FACE_WIDTHS = 1.5
"""A hand within this many face widths of the mouth counts as near the face."""


@dataclass(frozen=True)
class Point:
    """Pixel coordinates in the analyzed frame."""

    x: float
    y: float

    def distance(self, other: Point) -> float:
        return float(np.hypot(self.x - other.x, self.y - other.y))


def mean_point(points: Sequence[Point]) -> Point:
    return Point(x=float(np.mean([p.x for p in points])), y=float(np.mean([p.y for p in points])))


@dataclass(frozen=True)
class HandLandmarks:
    """One detected hand."""

    points: tuple[Point, ...]
    """21 landmarks in MediaPipe Hands order."""
    handedness: str
    """"Left" or "Right" as reported by MediaPipe. MediaPipe assumes a
    mirrored (selfie) image, so with a non-mirrored rear camera the label is
    swapped. Do not rely on it for anything important."""
    score: float
    """Handedness classification confidence (0..1)."""

    @property
    def fingertips(self) -> tuple[Point, ...]:
        return tuple(self.points[i] for i in FINGERTIPS)

    @property
    def palm_center(self) -> Point:
        return mean_point([self.points[i] for i in PALM])

    @property
    def wrist(self) -> Point:
        return self.points[WRIST]


@dataclass(frozen=True)
class FaceLandmarks:
    """The detected face, reduced to what the detection pipeline needs."""

    mouth_center: Point
    mouth_left: Point
    mouth_right: Point
    upper_lip: Point
    lower_lip: Point
    face_left: Point
    face_right: Point
    bbox: tuple[float, float, float, float]
    """(x_min, y_min, x_max, y_max) over all face landmarks, in pixels."""

    @property
    def width(self) -> float:
        """Face width at cheek level in pixels; used to normalize distances."""
        return self.face_left.distance(self.face_right)

    @property
    def mouth_opening(self) -> float:
        """Distance between inner upper and lower lip, in pixels."""
        return self.upper_lip.distance(self.lower_lip)


@dataclass(frozen=True)
class FrameLandmarks:
    """Landmarks for one frame."""

    hands: tuple[HandLandmarks, ...]
    face: FaceLandmarks | None
    timestamp: float
    inference_ms: float

    @property
    def has_face(self) -> bool:
        return self.face is not None

    @property
    def has_hand(self) -> bool:
        return len(self.hands) > 0

    def hand_near_face(self, max_face_widths: float = NEAR_FACE_WIDTHS) -> bool:
        """True when a hand point is within ``max_face_widths`` of the mouth.

        A coarse check used to keep inference running while a hand is at the
        face; the precise, normalized feature is computed in ``features``.
        If a hand is visible but the face is not (for example, the hand covers
        it), the result is True, to stay on the safe side.
        """
        if not self.hands:
            return False
        if self.face is None:
            return True
        limit = max_face_widths * self.face.width
        mouth = self.face.mouth_center
        return any(
            p.distance(mouth) <= limit
            for hand in self.hands
            for p in (*hand.fingertips, hand.palm_center)
        )


# --------------------------------------------------------------------- conversion


def _to_points(normalized: Sequence[Any], width: int, height: int) -> tuple[Point, ...]:
    """Convert MediaPipe normalized landmarks (objects with .x, .y in 0..1) to pixels."""
    return tuple(Point(x=float(lm.x) * width, y=float(lm.y) * height) for lm in normalized)


def hand_from_normalized(
    normalized: Sequence[Any], handedness: str, score: float, width: int, height: int
) -> HandLandmarks:
    """Build a HandLandmarks from 21 normalized landmarks."""
    if len(normalized) != NUM_HAND_LANDMARKS:
        raise ValueError(f"expected {NUM_HAND_LANDMARKS} hand landmarks, got {len(normalized)}")
    return HandLandmarks(
        points=_to_points(normalized, width, height), handedness=handedness, score=float(score)
    )


def face_from_normalized(normalized: Sequence[Any], width: int, height: int) -> FaceLandmarks:
    """Build a FaceLandmarks from a Face Mesh landmark list (468 or 478 points)."""
    if len(normalized) < MIN_FACE_LANDMARKS:
        raise ValueError(f"expected at least {MIN_FACE_LANDMARKS} face landmarks")
    pts = _to_points(normalized, width, height)
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    mouth = [pts[UPPER_LIP], pts[LOWER_LIP], pts[MOUTH_LEFT], pts[MOUTH_RIGHT]]
    return FaceLandmarks(
        mouth_center=mean_point(mouth),
        mouth_left=pts[MOUTH_LEFT],
        mouth_right=pts[MOUTH_RIGHT],
        upper_lip=pts[UPPER_LIP],
        lower_lip=pts[LOWER_LIP],
        face_left=pts[FACE_LEFT],
        face_right=pts[FACE_RIGHT],
        bbox=(min(xs), min(ys), max(xs), max(ys)),
    )


# ----------------------------------------------------------------------- detector


class LandmarkDetector:
    """Run MediaPipe hand and face landmark models on BGR frames.

    Args:
        hand_model: Path to ``hand_landmarker.task``.
        face_model: Path to ``face_landmarker.task``.
        max_hands: Maximum number of hands to detect.
        min_hand_confidence: Minimum detection/tracking confidence for hands.
        min_face_confidence: Minimum detection/tracking confidence for the face.
    """

    def __init__(
        self,
        hand_model: str | Path,
        face_model: str | Path,
        max_hands: int = 2,
        min_hand_confidence: float = 0.5,
        min_face_confidence: float = 0.5,
    ) -> None:
        # Imported here so modules that only need the types do not load MediaPipe.
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        mode = vision.RunningMode.VIDEO
        self._hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(hand_model)),
                running_mode=mode,
                num_hands=max_hands,
                min_hand_detection_confidence=min_hand_confidence,
                min_hand_presence_confidence=min_hand_confidence,
                min_tracking_confidence=min_hand_confidence,
            )
        )
        self._face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(face_model)),
                running_mode=mode,
                num_faces=1,
                min_face_detection_confidence=min_face_confidence,
                min_face_presence_confidence=min_face_confidence,
                min_tracking_confidence=min_face_confidence,
            )
        )
        self._last_ts_ms = -1
        self._closed = False

    def detect(self, image: np.ndarray, timestamp: float) -> FrameLandmarks:
        """Detect hands and face in a BGR frame.

        Args:
            image: BGR uint8 image (as delivered by the capture module).
            timestamp: Frame time in seconds. MediaPipe VIDEO mode requires
                increasing timestamps; equal or decreasing values are nudged
                forward by 1 ms.
        """
        if self._closed:
            raise RuntimeError("LandmarkDetector is closed")
        height, width = image.shape[:2]
        ts_ms = max(int(timestamp * 1000), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms

        start = time.perf_counter()
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        hand_result = self._hands.detect_for_video(mp_image, ts_ms)
        face_result = self._face.detect_for_video(mp_image, ts_ms)
        elapsed_ms = (time.perf_counter() - start) * 1000

        hands = []
        for i, normalized in enumerate(hand_result.hand_landmarks):
            label, score = "Unknown", 0.0
            if i < len(hand_result.handedness) and hand_result.handedness[i]:
                category = hand_result.handedness[i][0]
                label, score = category.category_name, category.score
            hands.append(hand_from_normalized(normalized, label, score, width, height))
        face = None
        if face_result.face_landmarks:
            face = face_from_normalized(face_result.face_landmarks[0], width, height)
        return FrameLandmarks(
            hands=tuple(hands), face=face, timestamp=timestamp, inference_ms=elapsed_ms
        )

    def close(self) -> None:
        if not self._closed:
            self._hands.close()
            self._face.close()
            self._closed = True

    def __enter__(self) -> LandmarkDetector:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
