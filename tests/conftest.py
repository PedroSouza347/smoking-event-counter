"""Shared fixtures: synthetic landmarks, images and signal sequences.

Everything here is deterministic and needs no camera, network or GUI.
Fixtures return small builder objects or functions so each test can make
exactly the input it needs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
import pytest

from smoking_counter.event_fsm import FrameSignals, LightingEvent, LightingEventFSM
from smoking_counter.landmarks import FaceLandmarks, FrameLandmarks, HandLandmarks, Point

# ------------------------------------------------------------------ landmarks


def build_face(center: Point, width: float) -> FaceLandmarks:
    """Face of the given width (between landmarks 234 and 454) with the mouth at ``center``."""
    half = width / 2
    s = width / 100  # proportions of a 100 px wide face
    return FaceLandmarks(
        mouth_center=center,
        mouth_left=Point(center.x - 20 * s, center.y),
        mouth_right=Point(center.x + 20 * s, center.y),
        upper_lip=Point(center.x, center.y - 4 * s),
        lower_lip=Point(center.x, center.y + 4 * s),
        face_left=Point(center.x - half, center.y - 40 * s),
        face_right=Point(center.x + half, center.y - 40 * s),
        bbox=(center.x - half, center.y - 140 * s, center.x + half, center.y + 30 * s),
    )


def build_hand_box(x0: float, y0: float, size: float = 60.0) -> HandLandmarks:
    """21 points spread over a ``size`` square with top-left corner ``(x0, y0)``."""
    pts = [Point(x0 + size * (i % 5) / 4, y0 + size * (i // 5) / 4) for i in range(21)]
    return HandLandmarks(points=tuple(pts), handedness="Right", score=1.0)


@pytest.fixture
def make_face() -> Callable[..., FaceLandmarks]:
    """``make_face(center=Point, width=float)``."""
    return build_face


@pytest.fixture
def make_hand_box() -> Callable[..., HandLandmarks]:
    """``make_hand_box(x0, y0, size=60)``."""
    return build_hand_box


# --------------------------------------------------------------------- images

FRAME_SIZE = (640, 480)
SKIN = (120, 150, 200)  # BGR; HSV S ~102, V 200: below the default flame S threshold
ORANGE = (0, 140, 255)  # H ~16, S 255, V 255
WHITE = (255, 255, 255)


@dataclass(frozen=True)
class Scene:
    """Builder for synthetic 640x480 BGR frames."""

    mouth: Point = Point(320.0, 260.0)

    def blank(self) -> np.ndarray:
        """Dark room with a skin-colored face around the mouth."""
        w, h = FRAME_SIZE
        img = np.full((h, w, 3), 40, dtype=np.uint8)
        center = (int(self.mouth.x), int(self.mouth.y) - 50)
        cv2.ellipse(img, center, (45, 70), 0, 0, 360, SKIN, -1)
        return img

    @staticmethod
    def draw_flame(img: np.ndarray, center: tuple[int, int], scale: float = 1.0) -> None:
        """Orange teardrop with an overexposed white core, like a lighter flame on camera."""
        cx, cy = center
        cv2.ellipse(img, (cx, cy), (int(5 * scale), int(11 * scale)), 0, 0, 360, ORANGE, -1)
        core = (int(3 * scale), int(6 * scale))
        cv2.ellipse(img, (cx, cy + int(2 * scale)), core, 0, 0, 360, WHITE, -1)


@pytest.fixture
def scene() -> Scene:
    return Scene()


def write_video(path, seconds: float, flames: list[tuple[float, float]], fps: float = 15.0):
    """Synthetic recording (MJPG): a face, and a lighter flame during each ``(start, end)``."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, FRAME_SIZE)
    scene = Scene()
    for i in range(round(seconds * fps)):
        t = i / fps
        img = scene.blank()
        if any(start <= t < end for start, end in flames):
            scene.draw_flame(img, (345, 285))
        writer.write(img)
    writer.release()
    return path


class FakeDetector:
    """Landmark detector stand-in: a face with a hand at the mouth in every frame.

    Matches the face drawn by :class:`Scene` and the flame position used by
    :func:`write_video`. Every instance is recorded in ``instances``.
    """

    instances: list[FakeDetector] = []

    def __init__(self) -> None:
        self.closed = False
        self.timestamps: list[float] = []
        FakeDetector.instances.append(self)

    def detect(self, image: np.ndarray, timestamp: float) -> FrameLandmarks:
        self.timestamps.append(timestamp)
        face = build_face(Scene.mouth, 90.0)
        hand = build_hand_box(300, 250, 30)
        return FrameLandmarks(hands=(hand,), face=face, timestamp=timestamp, inference_ms=1.0)

    def close(self) -> None:
        self.closed = True


# -------------------------------------------------------------------- signals

FPS = 15.0


class Signals:
    """Builder for per-frame state machine inputs at 15 FPS."""

    dt = 1 / FPS

    @staticmethod
    def segment(
        start: float,
        seconds: float,
        distance: float | None = None,
        flame: bool = False,
        confidence: float = 0.9,
    ) -> list[FrameSignals]:
        n = round(seconds * FPS)
        return [
            FrameSignals(start + i / FPS, distance, flame, confidence if flame else 0.0)
            for i in range(n)
        ]

    @classmethod
    def lighting(cls, start: float) -> list[FrameSignals]:
        """One lighting action: hand rises to the mouth, lighter lit for 2 s, hand goes down."""
        return (
            cls.segment(start, 1.0, distance=1.5)
            + cls.segment(start + 1.0, 0.5, distance=0.5)
            + cls.segment(start + 1.5, 2.0, distance=0.6, flame=True)
            + cls.segment(start + 3.5, 1.5, distance=2.0)
        )

    @staticmethod
    def run(fsm: LightingEventFSM, frames: list[FrameSignals]) -> list[LightingEvent]:
        """Feed every frame and return the emitted events."""
        return [e for f in frames if (e := fsm.update(f)) is not None]


@pytest.fixture
def signals() -> type[Signals]:
    return Signals
