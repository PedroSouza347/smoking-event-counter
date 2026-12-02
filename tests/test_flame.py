"""Tests for smoking_counter.flame using synthetic images (no camera)."""

from __future__ import annotations

import statistics
import time

import cv2
import numpy as np
import pytest

from smoking_counter.flame import NO_FLAME, FlameDetector, flame_roi
from smoking_counter.landmarks import Point

W, H = 640, 480
MOUTH = Point(320.0, 260.0)
FACE_WIDTH = 90.0

# BGR colors
SKIN = (120, 150, 200)  # HSV S ~102, V 200: below the default S threshold
ORANGE = (0, 140, 255)  # H ~16, S 255, V 255
WHITE = (255, 255, 255)


@pytest.fixture
def face(make_face):
    return make_face(MOUTH, FACE_WIDTH)


@pytest.fixture
def roi(face):
    return flame_roi(face, [], (W, H))


@pytest.fixture
def img(scene) -> np.ndarray:
    return scene.blank()


# ------------------------------------------------------------------- ROI


def test_roi_is_a_square_around_the_mouth(roi) -> None:
    assert roi == (230, 170, 410, 350)  # mouth +- 1 face width


def test_roi_scales_with_face_width(make_face, roi) -> None:
    small = flame_roi(make_face(MOUTH, 45.0), [], (W, H))
    assert small is not None
    assert small[2] - small[0] == pytest.approx((roi[2] - roi[0]) / 2, abs=2)


def test_roi_size_parameters(face) -> None:
    roi = flame_roi(face, [], (W, H), mouth_face_widths=0.5)
    assert roi == (275, 215, 365, 305)


def test_roi_includes_hand_near_face_only(face, roi, make_hand_box) -> None:
    near = make_hand_box(380, 260)  # just right of the mouth
    far = make_hand_box(20, 20)  # top-left corner, far from the face
    with_hands = flame_roi(face, [near, far], (W, H))
    assert with_hands is not None
    assert with_hands[2] > roi[2]  # extended to the right by the near hand
    assert with_hands[0] == roi[0] and with_hands[1] == roi[1]  # far hand ignored


def test_roi_without_face_uses_hands(make_hand_box) -> None:
    assert flame_roi(None, [make_hand_box(100, 100)], (W, H)) == (70, 70, 190, 190)


def test_roi_none_without_face_or_hands() -> None:
    assert flame_roi(None, [], (W, H)) is None


def test_roi_is_clipped_to_frame(make_face) -> None:
    roi = flame_roi(make_face(Point(10, 10), FACE_WIDTH), [], (W, H))
    assert roi is not None and roi[0] == 0 and roi[1] == 0


def test_roi_entirely_outside_the_frame_is_none(make_face) -> None:
    assert flame_roi(make_face(Point(-500, -500), FACE_WIDTH), [], (W, H)) is None


def test_roi_with_degenerate_face_falls_back_to_hands(make_face, make_hand_box) -> None:
    tiny = make_face(MOUTH, 0.5)  # width below 1 px
    assert flame_roi(tiny, [make_hand_box(100, 100)], (W, H)) == (70, 70, 190, 190)


# ------------------------------------------------------------- detection


def test_flame_inside_roi_is_detected(img, scene, roi) -> None:
    scene.draw_flame(img, (345, 285))
    result = FlameDetector().detect(img, roi)
    assert result.present and result.blob is not None
    x0, y0, x1, y1 = result.blob.bbox
    assert x0 <= 345 <= x1 and y0 <= 285 <= y1
    assert result.peak_value == 255
    assert 0.5 < result.confidence <= 1.0
    assert 4 <= result.area <= 1500
    assert result.roi == roi and result.candidates >= 1 and result.processing_ms >= 0


def test_flame_outside_roi_is_not_detected(img, scene, roi) -> None:
    scene.draw_flame(img, (60, 60))
    assert not FlameDetector().detect(img, roi).present


def test_no_roi_means_no_detection(img, scene) -> None:
    scene.draw_flame(img, (345, 285))
    result = FlameDetector().detect(img, None)
    assert result is NO_FLAME
    assert not result.present and result.roi is None


def test_empty_roi_means_no_detection(img) -> None:
    assert FlameDetector().detect(img, (700, 500, 800, 600)) is NO_FLAME


def test_no_flame_result_properties() -> None:
    assert NO_FLAME.area == 0 and NO_FLAME.peak_value == 0 and NO_FLAME.confidence == 0.0


def test_empty_scene_has_no_flame(img, roi) -> None:
    assert not FlameDetector().detect(img, roi).present


def test_large_orange_object_is_rejected(img, roi) -> None:
    cv2.rectangle(img, (240, 280), (300, 340), ORANGE, -1)  # 3721 px, above max area
    assert not FlameDetector().detect(img, roi).present


def test_white_glare_without_flame_color_is_rejected(img, roi) -> None:
    cv2.circle(img, (300, 220), 4, WHITE, -1)  # e.g. a reflection on glasses
    assert not FlameDetector().detect(img, roi).present


def test_dim_orange_blob_is_rejected(img, roi) -> None:
    cv2.circle(img, (345, 285), 6, (0, 70, 140), -1)  # orange but V ~140
    assert not FlameDetector().detect(img, roi).present


def test_bright_but_not_peak_orange_is_rejected(img, roi) -> None:
    cv2.circle(img, (345, 285), 6, (0, 115, 230), -1)  # V 230: in the color range, below peak
    assert not FlameDetector().detect(img, roi).present
    assert FlameDetector(min_peak_value=220).detect(img, roi).present


def test_thin_line_is_rejected_by_compactness(img, roi) -> None:
    cv2.line(img, (250, 330), (380, 200), ORANGE, 1)  # diagonal: low fill ratio
    assert not FlameDetector(max_blob_area=1000).detect(img, roi).present


def test_tiny_spot_is_rejected_by_min_area(img, roi) -> None:
    img[285, 345] = ORANGE  # a single pixel
    assert not FlameDetector(min_blob_area=4).detect(img, roi).present
    assert FlameDetector(min_blob_area=1).detect(img, roi).present


def test_skin_is_not_a_flame(img, roi) -> None:
    cv2.circle(img, (330, 290), 20, SKIN, -1)  # a hand at the mouth
    assert not FlameDetector().detect(img, roi).present


def test_min_confidence_filter(img, roi) -> None:
    cv2.ellipse(img, (260, 200), (9, 3), 45, 0, 360, ORANGE, -1)  # passes, but not compact
    confidence = FlameDetector().detect(img, roi).confidence
    assert 0 < confidence < 1
    assert FlameDetector(min_confidence=confidence).detect(img, roi).present
    assert not FlameDetector(min_confidence=confidence + 0.01).detect(img, roi).present


def test_most_confident_blob_wins(img, scene, roi) -> None:
    # A less compact flame-colored blob (tilted thin ellipse) and a compact flame.
    cv2.ellipse(img, (260, 200), (9, 3), 45, 0, 360, ORANGE, -1)
    scene.draw_flame(img, (345, 285))
    detector = FlameDetector()
    result = detector.detect(img, roi)
    assert result.blob is not None and result.blob.bbox[0] > 320
    only_tilted = detector.detect(img, (240, 180, 280, 220))
    assert only_tilted.present  # the tilted blob also passes the filters ...
    assert only_tilted.confidence < result.confidence  # ... but scores lower


def test_custom_hsv_range(img, roi) -> None:
    cv2.circle(img, (345, 285), 5, (255, 0, 0), -1)  # blue blob
    blue = FlameDetector(hsv_ranges=[((100, 120, 200), (130, 255, 255))])
    assert blue.detect(img, roi).present
    assert not FlameDetector().detect(img, roi).present


def test_processing_time_under_2_ms(img, scene, roi) -> None:
    scene.draw_flame(img, (345, 285))
    detector = FlameDetector()
    detector.detect(img, roi)  # warm-up
    times = []
    for _ in range(50):
        t0 = time.perf_counter()
        detector.detect(img, roi)
        times.append((time.perf_counter() - t0) * 1000)
    assert statistics.median(times) < 2.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hsv_ranges": []},
        {"min_blob_area": 0},
        {"min_blob_area": 10, "max_blob_area": 5},
        {"core_value": 300},
        {"min_peak_value": -1},
        {"min_color_fraction": 1.5},
        {"min_fill_ratio": -0.1},
        {"min_confidence": 2},
    ],
)
def test_invalid_arguments(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        FlameDetector(**kwargs)
