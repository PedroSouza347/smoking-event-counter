"""Tests for smoking_counter.flame using synthetic images (no camera)."""

from __future__ import annotations

import statistics
import time

import cv2
import numpy as np
import pytest

from smoking_counter.flame import FlameDetector, flame_roi
from smoking_counter.landmarks import FaceLandmarks, HandLandmarks, Point

W, H = 640, 480
MOUTH = Point(320.0, 260.0)
FACE_WIDTH = 90.0

# BGR colors
SKIN = (120, 150, 200)  # HSV S ~102, V 200: below the default S threshold
ORANGE = (0, 140, 255)  # H ~16, S 255, V 255
WHITE = (255, 255, 255)


def make_face(center: Point = MOUTH, width: float = FACE_WIDTH) -> FaceLandmarks:
    half = width / 2
    return FaceLandmarks(
        mouth_center=center,
        mouth_left=Point(center.x - 18, center.y),
        mouth_right=Point(center.x + 18, center.y),
        upper_lip=Point(center.x, center.y - 4),
        lower_lip=Point(center.x, center.y + 4),
        face_left=Point(center.x - half, center.y - 35),
        face_right=Point(center.x + half, center.y - 35),
        bbox=(center.x - half, center.y - 120, center.x + half, center.y + 25),
    )


def make_hand(x0: float, y0: float, size: float = 60.0) -> HandLandmarks:
    """21 points spread over a ``size`` square with top-left corner (x0, y0)."""
    pts = [Point(x0 + size * (i % 5) / 4, y0 + size * (i // 5) / 4) for i in range(21)]
    return HandLandmarks(points=tuple(pts), handedness="Right", score=1.0)


def scene() -> np.ndarray:
    """Dark room with a skin-colored face around the mouth."""
    img = np.full((H, W, 3), 40, dtype=np.uint8)
    cv2.ellipse(img, (int(MOUTH.x), int(MOUTH.y) - 50), (45, 70), 0, 0, 360, SKIN, -1)
    return img


def draw_flame(img: np.ndarray, center: tuple[int, int], scale: float = 1.0) -> None:
    """Orange teardrop with an overexposed white core, like a lighter flame on camera."""
    cx, cy = center
    cv2.ellipse(img, (cx, cy), (int(5 * scale), int(11 * scale)), 0, 0, 360, ORANGE, -1)
    cv2.ellipse(
        img, (cx, cy + int(2 * scale)), (int(3 * scale), int(6 * scale)), 0, 0, 360, WHITE, -1
    )


ROI = flame_roi(make_face(), [], (W, H))


# ------------------------------------------------------------------- ROI


def test_roi_is_a_square_around_the_mouth() -> None:
    assert ROI == (230, 170, 410, 350)  # mouth +- 1 face width


def test_roi_scales_with_face_width() -> None:
    small = flame_roi(make_face(width=45.0), [], (W, H))
    assert small is not None and ROI is not None
    assert small[2] - small[0] == pytest.approx((ROI[2] - ROI[0]) / 2, abs=2)


def test_roi_includes_hand_near_face_only() -> None:
    near = make_hand(380, 260)  # just right of the mouth
    far = make_hand(20, 20)  # top-left corner, far from the face
    roi = flame_roi(make_face(), [near, far], (W, H))
    assert roi is not None
    assert roi[2] > ROI[2]  # extended to the right by the near hand
    assert roi[0] == ROI[0] and roi[1] == ROI[1]  # far hand ignored


def test_roi_without_face_uses_hands() -> None:
    roi = flame_roi(None, [make_hand(100, 100)], (W, H))
    assert roi == (70, 70, 190, 190)


def test_roi_none_without_face_or_hands() -> None:
    assert flame_roi(None, [], (W, H)) is None


def test_roi_is_clipped_to_frame() -> None:
    roi = flame_roi(make_face(Point(10, 10)), [], (W, H))
    assert roi is not None and roi[0] == 0 and roi[1] == 0


# ------------------------------------------------------------- detection


def test_flame_inside_roi_is_detected() -> None:
    img = scene()
    draw_flame(img, (345, 285))
    result = FlameDetector().detect(img, ROI)
    assert result.present and result.blob is not None
    x0, y0, x1, y1 = result.blob.bbox
    assert x0 <= 345 <= x1 and y0 <= 285 <= y1
    assert result.peak_value == 255
    assert 0.5 < result.confidence <= 1.0
    assert 4 <= result.area <= 1500


def test_flame_outside_roi_is_not_detected() -> None:
    img = scene()
    draw_flame(img, (60, 60))
    assert not FlameDetector().detect(img, ROI).present


def test_no_roi_means_no_detection() -> None:
    img = scene()
    draw_flame(img, (345, 285))
    result = FlameDetector().detect(img, None)
    assert not result.present and result.roi is None


def test_empty_scene_has_no_flame() -> None:
    assert not FlameDetector().detect(scene(), ROI).present


def test_large_orange_object_is_rejected() -> None:
    img = scene()
    cv2.rectangle(img, (240, 280), (300, 340), ORANGE, -1)  # 3600 px, above max area
    assert not FlameDetector().detect(img, ROI).present


def test_white_glare_without_flame_color_is_rejected() -> None:
    img = scene()
    cv2.circle(img, (300, 220), 4, WHITE, -1)  # e.g. a reflection on glasses
    assert not FlameDetector().detect(img, ROI).present


def test_dim_orange_blob_is_rejected() -> None:
    img = scene()
    cv2.circle(img, (345, 285), 6, (0, 70, 140), -1)  # orange but V ~140
    assert not FlameDetector().detect(img, ROI).present


def test_thin_line_is_rejected_by_compactness() -> None:
    img = scene()
    cv2.line(img, (250, 330), (380, 200), ORANGE, 1)  # diagonal: low fill ratio
    assert not FlameDetector(max_blob_area=1000).detect(img, ROI).present


def test_skin_is_not_a_flame() -> None:
    img = scene()
    cv2.circle(img, (330, 290), 20, SKIN, -1)  # a hand at the mouth
    assert not FlameDetector().detect(img, ROI).present


def test_best_blob_wins() -> None:
    img = scene()
    draw_flame(img, (345, 285))
    cv2.circle(img, (260, 200), 3, (0, 165, 230), -1)  # smaller, duller orange spot
    result = FlameDetector().detect(img, ROI)
    assert result.blob is not None
    assert result.blob.bbox[0] > 320


def test_custom_hsv_range() -> None:
    img = scene()
    cv2.circle(img, (345, 285), 5, (255, 0, 0), -1)  # blue blob
    blue = FlameDetector(hsv_ranges=[((100, 120, 200), (130, 255, 255))])
    assert blue.detect(img, ROI).present
    assert not FlameDetector().detect(img, ROI).present


def test_processing_time_under_2_ms() -> None:
    img = scene()
    draw_flame(img, (345, 285))
    detector = FlameDetector()
    detector.detect(img, ROI)  # warm-up
    times = []
    for _ in range(50):
        t0 = time.perf_counter()
        detector.detect(img, ROI)
        times.append((time.perf_counter() - t0) * 1000)
    assert statistics.median(times) < 2.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hsv_ranges": []},
        {"min_blob_area": 0},
        {"min_blob_area": 10, "max_blob_area": 5},
        {"core_value": 300},
        {"min_color_fraction": 1.5},
        {"min_fill_ratio": -0.1},
    ],
)
def test_invalid_arguments(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        FlameDetector(**kwargs)
