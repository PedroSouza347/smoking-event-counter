"""Tests for smoking_counter.landmarks.

Conversion logic is tested with fake landmark objects, so no model is needed.
Tests that run the real MediaPipe models are skipped when the models have not
been downloaded (``smoking-counter models download``). No images of people are
used: the repository must not contain them.
"""

from __future__ import annotations

import ast
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from smoking_counter.landmarks import (
    FACE_LEFT,
    FACE_RIGHT,
    LOWER_LIP,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    UPPER_LIP,
    Point,
    face_from_normalized,
    hand_from_normalized,
    mean_point,
)
from smoking_counter.models import missing_models

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODELS_PRESENT = not missing_models(MODEL_DIR)
needs_models = pytest.mark.skipif(not MODELS_PRESENT, reason="MediaPipe models not downloaded")


def _lm(x: float, y: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=0.0)


def test_point_distance_and_mean() -> None:
    assert Point(0, 0).distance(Point(3, 4)) == pytest.approx(5.0)
    assert mean_point([Point(0, 0), Point(2, 4)]) == Point(1.0, 2.0)


def test_hand_conversion_to_pixels() -> None:
    normalized = [_lm(i / 100, i / 200) for i in range(21)]
    hand = hand_from_normalized(normalized, "Right", 0.9, width=640, height=480)
    assert len(hand.points) == 21
    assert hand.points[8] == Point(0.08 * 640, 0.04 * 480)
    assert hand.wrist == Point(0.0, 0.0)
    assert len(hand.fingertips) == 5
    assert hand.fingertips[1] == hand.points[8]  # index fingertip
    expected_palm = mean_point([hand.points[i] for i in (0, 5, 9, 13, 17)])
    assert hand.palm_center == expected_palm
    assert hand.handedness == "Right"
    assert hand.score == pytest.approx(0.9)


def test_hand_needs_21_landmarks() -> None:
    with pytest.raises(ValueError):
        hand_from_normalized([_lm(0, 0)] * 20, "Left", 1.0, 640, 480)


def test_face_conversion() -> None:
    normalized = [_lm(0.5, 0.5) for _ in range(478)]
    normalized[UPPER_LIP] = _lm(0.50, 0.60)
    normalized[LOWER_LIP] = _lm(0.50, 0.64)
    normalized[MOUTH_LEFT] = _lm(0.45, 0.62)
    normalized[MOUTH_RIGHT] = _lm(0.55, 0.62)
    normalized[FACE_LEFT] = _lm(0.35, 0.50)
    normalized[FACE_RIGHT] = _lm(0.65, 0.50)
    normalized[10] = _lm(0.50, 0.30)  # forehead: extends the bbox upwards

    face = face_from_normalized(normalized, width=640, height=480)
    assert face.mouth_center.x == pytest.approx(0.50 * 640)
    assert face.mouth_center.y == pytest.approx(0.62 * 480)
    assert face.width == pytest.approx(0.30 * 640)
    assert face.mouth_opening == pytest.approx(0.04 * 480)
    assert face.bbox == pytest.approx((0.35 * 640, 0.30 * 480, 0.65 * 640, 0.64 * 480))


def test_face_needs_full_mesh() -> None:
    with pytest.raises(ValueError):
        face_from_normalized([_lm(0, 0)] * 100, 640, 480)


def test_only_landmarks_module_imports_mediapipe() -> None:
    offenders = []
    for path in (ROOT / "src" / "smoking_counter").glob("*.py"):
        if path.name == "landmarks.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(n == "mediapipe" or n.startswith("mediapipe.") for n in names):
                offenders.append(path.name)
    assert offenders == []


# ------------------------------------------------------------- real models


@pytest.fixture(scope="module")
def detector():
    from smoking_counter.landmarks import LandmarkDetector
    from smoking_counter.models import require_models

    paths = require_models(MODEL_DIR)
    det = LandmarkDetector(paths["hand"], paths["face"])
    yield det
    det.close()


@needs_models
def test_detector_on_empty_scene_finds_nothing(detector) -> None:
    image = np.full((480, 640, 3), 120, dtype=np.uint8)
    result = detector.detect(image, 0.0)
    assert result.hands == ()
    assert result.face is None
    assert not result.has_face and not result.has_hand
    assert result.inference_ms > 0


@needs_models
def test_detector_accepts_repeated_and_decreasing_timestamps(detector) -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    detector.detect(image, 10.0)
    detector.detect(image, 10.0)  # same timestamp
    detector.detect(image, 9.0)  # earlier timestamp (e.g. after a reconnect)


@needs_models
def test_detector_speed_allows_10_fps(detector) -> None:
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(3)]
    for i in range(3):
        detector.detect(frames[i], 100 + i / 15)
    n = 15
    start = time.perf_counter()
    for i in range(n):
        detector.detect(frames[i % 3], 101 + i / 15)
    per_frame_ms = (time.perf_counter() - start) * 1000 / n
    # 10 FPS needs < 100 ms per frame. Looser bound on shared CI runners.
    assert per_frame_ms < 200, per_frame_ms


@needs_models
def test_closed_detector_raises() -> None:
    from smoking_counter.landmarks import LandmarkDetector
    from smoking_counter.models import require_models

    paths = require_models(MODEL_DIR)
    with LandmarkDetector(paths["hand"], paths["face"]) as det:
        pass
    with pytest.raises(RuntimeError):
        det.detect(np.zeros((48, 64, 3), np.uint8), 0.0)
