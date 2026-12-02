"""Tests for smoking_counter.features (pure geometry, no camera or models)."""

from __future__ import annotations

import pytest

from smoking_counter.features import (
    ProximityTracker,
    hand_reference_points,
    hand_to_mouth_distance,
)
from smoking_counter.landmarks import FaceLandmarks, FrameLandmarks, HandLandmarks, Point

FACE_WIDTH = 100.0
MOUTH = Point(320.0, 300.0)


def make_face(scale: float = 1.0, center: Point = MOUTH) -> FaceLandmarks:
    """Face whose width is FACE_WIDTH * scale with the mouth at ``center``."""
    half = FACE_WIDTH * scale / 2

    def p(dx: float, dy: float) -> Point:
        return Point(center.x + dx * scale, center.y + dy * scale)

    return FaceLandmarks(
        mouth_center=center,
        mouth_left=p(-20, 0),
        mouth_right=p(20, 0),
        upper_lip=p(0, -4),
        lower_lip=p(0, 4),
        face_left=Point(center.x - half, center.y - 40 * scale),
        face_right=Point(center.x + half, center.y - 40 * scale),
        bbox=(center.x - half, center.y - 140 * scale, center.x + half, center.y + 30 * scale),
    )


def make_hand(
    offset: tuple[float, float], scale: float = 1.0, center: Point = MOUTH
) -> HandLandmarks:
    """Hand shaped like an open palm, placed ``offset`` (in face-width units at
    scale 1) from the mouth. Fingertips point up toward the mouth."""
    ox, oy = offset[0] * FACE_WIDTH * scale, offset[1] * FACE_WIDTH * scale
    base = Point(center.x + ox, center.y + oy)
    pts = []
    for i in range(21):
        finger, joint = divmod(max(i - 1, 0), 4)
        dx = (finger - 2) * 12 * scale
        dy = 0.0 if i == 0 else (30 + joint * 12) * scale * -1
        pts.append(Point(base.x + dx, base.y + 60 * scale + dy))
    # Index 4, 8, 12, 16, 20 are fingertips and sit 60*scale - 66*scale ~ above base.
    return HandLandmarks(points=tuple(pts), handedness="Right", score=1.0)


def frame(
    hands: list[HandLandmarks], face: FaceLandmarks | None, ts: float = 0.0
) -> FrameLandmarks:
    return FrameLandmarks(hands=tuple(hands), face=face, timestamp=ts, inference_ms=1.0)


# --------------------------------------------------------------- distance


def test_reference_points_are_fingertips_and_palm() -> None:
    hand = make_hand((0, 1))
    points = hand_reference_points(hand)
    assert len(points) == 6
    assert points[:5] == hand.fingertips
    assert points[5] == hand.palm_center


def test_missing_hand_or_face_gives_none() -> None:
    assert hand_to_mouth_distance([], make_face()) is None
    assert hand_to_mouth_distance([make_hand((0, 0))], None) is None


def test_hand_at_mouth_is_below_threshold() -> None:
    d = hand_to_mouth_distance([make_hand((0, 0))], make_face())
    assert d is not None and d < 0.2


def test_hand_far_from_mouth() -> None:
    d = hand_to_mouth_distance([make_hand((0, 2.5))], make_face())
    assert d is not None and d > 1.5


def test_nearest_hand_wins() -> None:
    far = make_hand((0, 3))
    near = make_hand((0.1, 0))
    d_both = hand_to_mouth_distance([far, near], make_face())
    assert d_both == pytest.approx(hand_to_mouth_distance([near], make_face()))


def test_single_fingertip_near_mouth_counts() -> None:
    hand = make_hand((0, 3))
    points = list(hand.points)
    points[8] = MOUTH  # index fingertip on the mouth, rest of the hand far away
    hand = HandLandmarks(points=tuple(points), handedness="Right", score=1.0)
    assert hand_to_mouth_distance([hand], make_face()) == pytest.approx(0.0)


@pytest.mark.parametrize("offset", [(0, 0.3), (0.5, 0.5), (1, 1.5), (0, 2)])
def test_distance_is_independent_of_camera_distance(offset: tuple[float, float]) -> None:
    # Moving from 50 cm to 100 cm halves every length in the image.
    near_cam = hand_to_mouth_distance([make_hand(offset, 1.0)], make_face(1.0))
    center = Point(200.0, 150.0)  # the face also moves in the image
    far_cam = hand_to_mouth_distance([make_hand(offset, 0.5, center)], make_face(0.5, center))
    assert near_cam is not None and far_cam is not None
    assert abs(near_cam - far_cam) / near_cam < 0.15
    assert far_cam == pytest.approx(near_cam, rel=1e-9)  # exact for a pure scale change


def test_degenerate_face_width_gives_none() -> None:
    face = make_face(scale=0.001)
    assert hand_to_mouth_distance([make_hand((0, 0))], face) is None


# ---------------------------------------------------------------- tracker


def _hand_at(distance: float) -> HandLandmarks:
    """Hand whose nearest reference point is exactly ``distance`` face widths below the mouth."""
    p = Point(MOUTH.x, MOUTH.y + distance * FACE_WIDTH)
    return HandLandmarks(points=(p,) * 21, handedness="Right", score=1.0)


def test_tracker_near_and_approach() -> None:
    t = ProximityTracker(threshold=0.6, window=1)
    f = t.update(frame([_hand_at(1.5)], make_face(), 0.0))
    assert f.raw == pytest.approx(1.5) and not f.near and not f.approach
    f = t.update(frame([_hand_at(0.2)], make_face(), 0.1))
    assert f.near and f.approach
    f = t.update(frame([_hand_at(0.1)], make_face(), 0.2))
    assert f.near and not f.approach  # approach is reported once


def test_tracker_median_ignores_single_spike() -> None:
    t = ProximityTracker(threshold=0.6, window=3)
    for i, d in enumerate([0.2, 0.2, 3.0, 0.2]):  # one bad frame
        f = t.update(frame([_hand_at(d)], make_face(), i / 15))
        assert f.near
    assert f.smoothed == pytest.approx(0.2)


def test_tracker_hysteresis_prevents_repeated_approaches() -> None:
    t = ProximityTracker(threshold=0.6, window=1, hysteresis=1.25)
    approaches = 0
    # Hovering around the threshold, never above 0.75.
    for i, d in enumerate([0.9, 0.58, 0.63, 0.59, 0.70, 0.61, 0.57, 0.74]):
        approaches += t.update(frame([_hand_at(d)], make_face(), i / 15)).approach
    assert approaches == 1
    assert t.update(frame([_hand_at(0.8)], make_face(), 1.0)).near is False


def test_ten_touches_give_ten_approaches() -> None:
    t = ProximityTracker(threshold=0.6, window=3)
    approaches = 0
    ts = 0.0
    for _ in range(10):
        # Hand rises to the mouth, stays briefly, and goes back down.
        for d in [2.0, 1.5, 1.0, 0.6, 0.3, 0.1, 0.1, 0.1, 0.3, 0.8, 1.5, 2.0, 2.0, 2.0]:
            approaches += t.update(frame([_hand_at(d)], make_face(), ts)).approach
            ts += 1 / 15
    assert approaches == 10


def test_face_memory_when_hand_hides_face() -> None:
    t = ProximityTracker(threshold=0.6, window=1, face_memory_s=0.5)
    t.update(frame([_hand_at(1.0)], make_face(), 0.0))
    f = t.update(frame([_hand_at(0.1)], None, 0.3))  # face hidden by the hand
    assert f.used_face_memory and f.raw == pytest.approx(0.1) and f.near
    f = t.update(frame([_hand_at(0.1)], None, 0.9))  # memory expired
    assert f.raw is None and not f.used_face_memory


def test_no_hand_clears_history() -> None:
    t = ProximityTracker(threshold=0.6, window=3)
    t.update(frame([_hand_at(0.1)], make_face(), 0.0))
    f = t.update(frame([], make_face(), 0.1))
    assert f.raw is None and f.smoothed is None and not f.near


def test_old_values_are_dropped_after_a_gap() -> None:
    t = ProximityTracker(threshold=0.6, window=3, max_gap_s=1.0)
    t.update(frame([_hand_at(0.1)], make_face(), 0.0))
    t.update(frame([_hand_at(0.1)], make_face(), 0.1))
    f = t.update(frame([_hand_at(2.0)], make_face(), 5.0))  # after a long pause
    assert f.smoothed == pytest.approx(2.0)


def test_reset() -> None:
    t = ProximityTracker(window=1)
    t.update(frame([_hand_at(0.1)], make_face(), 0.0))
    assert t.near
    t.reset()
    assert not t.near


@pytest.mark.parametrize(
    "kwargs",
    [{"threshold": 0}, {"window": 0}, {"hysteresis": 0.9}, {"face_memory_s": -1}, {"max_gap_s": 0}],
)
def test_invalid_arguments(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ProximityTracker(**kwargs)
