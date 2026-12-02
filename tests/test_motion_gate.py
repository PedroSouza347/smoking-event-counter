"""Tests for smoking_counter.motion_gate using synthetic frames."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from smoking_counter.motion_gate import MotionGate, changed_fraction

W, H = 640, 480
FPS = 15.0
METHODS = ["mog2", "frame_diff"]


def _background(seed: int = 0) -> np.ndarray:
    """Textured static scene (gradient plus blocks), like a room behind a desk."""
    rng = np.random.default_rng(seed)
    x = np.linspace(40, 200, W, dtype=np.float32)
    img = np.tile(x, (H, 1))
    for _ in range(12):
        x0, y0 = rng.integers(0, W - 80), rng.integers(0, H - 80)
        img[y0 : y0 + 80, x0 : x0 + 80] = rng.integers(30, 220)
    return np.repeat(img[:, :, None], 3, axis=2)


def _noisy(base: np.ndarray, rng: np.random.Generator, sigma: float = 3.0) -> np.ndarray:
    """Add camera-like sensor noise."""
    noisy = base + rng.normal(0, sigma, base.shape).astype(np.float32)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _with_square(base: np.ndarray, x: int, y: int, side: int, value: int = 250) -> np.ndarray:
    frame = base.copy()
    frame[y : y + side, x : x + side] = value
    return frame


def test_changed_fraction() -> None:
    mask = np.zeros((10, 10), np.uint8)
    mask[:5, :2] = 255
    assert changed_fraction(mask) == pytest.approx(0.10)
    assert changed_fraction(np.zeros((0, 0), np.uint8)) == 0.0


@pytest.mark.parametrize("method", METHODS)
def test_static_scene_closes_after_warmup(method: str) -> None:
    gate = MotionGate(method=method, threshold=0.01, hold_s=0.5, warmup_frames=10)
    rng = np.random.default_rng(1)
    base = _background()
    results = [gate.update(_noisy(base, rng), i / FPS) for i in range(150)]

    assert all(r.is_open for r in results[:10])  # warm-up keeps the gate open
    # After warm-up plus the hold time, every frame must be closed.
    first_closed = 10 + math.ceil(0.5 * FPS) + 1
    tail = results[first_closed:]
    assert all(not r.is_open for r in tail), [r.motion_ratio for r in tail if r.is_open]
    assert max(r.motion_ratio for r in tail) < 0.01


@pytest.mark.parametrize("method", METHODS)
def test_moving_square_opens_gate_within_two_frames(method: str) -> None:
    gate = MotionGate(method=method, threshold=0.01, hold_s=0.5, warmup_frames=10)
    rng = np.random.default_rng(2)
    base = _background()
    t = 0
    for _ in range(60):  # learn the static scene; gate closes
        result = gate.update(_noisy(base, rng), t / FPS)
        t += 1
    assert not result.is_open

    side = int(math.sqrt(0.05 * W * H))  # square covering 5% of the frame
    opened_at = None
    for k in range(10):
        frame = _noisy(_with_square(base, 100 + 12 * k, 150, side), rng)
        result = gate.update(frame, t / FPS)
        t += 1
        if result.is_open and opened_at is None:
            opened_at = k
    assert opened_at is not None and opened_at <= 1  # first or second frame


@pytest.mark.parametrize("method", METHODS)
def test_tiny_change_below_threshold_keeps_gate_closed(method: str) -> None:
    gate = MotionGate(method=method, threshold=0.01, hold_s=0.0, warmup_frames=10)
    rng = np.random.default_rng(3)
    base = _background()
    for i in range(40):
        gate.update(_noisy(base, rng), i / FPS)
    # A 12x12 px change is ~0.05% of the frame.
    results = [
        gate.update(_noisy(_with_square(base, 300 + 2 * k, 200, 12), rng), (40 + k) / FPS)
        for k in range(10)
    ]
    assert not any(r.is_open for r in results)


def test_hold_keeps_gate_open_then_closes() -> None:
    gate = MotionGate(method="frame_diff", threshold=0.01, hold_s=1.0, warmup_frames=1)
    base = _background()
    side = int(math.sqrt(0.05 * W * H))
    gate.update(base, 0.0)  # warm-up frame
    gate.update(base, 0.5)  # still within hold after warm-up
    assert not gate.update(base, 2.0).is_open

    moved = gate.update(_with_square(base, 100, 100, side), 3.0)
    assert moved.is_open and moved.motion

    # Same frame again: no motion, but held open for 1 s.
    still = _with_square(base, 100, 100, side)
    assert gate.update(still, 3.5).is_open
    assert gate.update(still, 4.0).is_open
    late = gate.update(still, 4.1)
    assert not late.is_open and not late.motion


def test_reset_restarts_warmup() -> None:
    gate = MotionGate(method="mog2", warmup_frames=3, hold_s=0.0)
    base = _background()
    for i in range(30):
        gate.update(base, i / FPS)
    assert not gate.update(base, 2.0).is_open
    gate.reset()
    result = gate.update(base, 2.1)
    assert result.is_open and result.warming_up


def test_grayscale_and_other_sizes_are_accepted() -> None:
    gate = MotionGate(method="frame_diff", warmup_frames=0, hold_s=0.0)
    gray = np.full((240, 320), 100, np.uint8)
    assert not gate.update(gray, 0.0).is_open
    assert not gate.update(gray, 0.1).is_open


@pytest.mark.parametrize(
    "kwargs",
    [{"method": "magic"}, {"threshold": 1.5}, {"hold_s": -1}, {"warmup_frames": -1}],
)
def test_invalid_arguments(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        MotionGate(**kwargs)


@pytest.mark.parametrize("method", METHODS)
def test_gate_is_fast(method: str) -> None:
    # Target is < 3 ms per 640x480 frame on the development machine; the bound
    # here is looser so shared CI runners do not cause flaky failures.
    gate = MotionGate(method=method)
    rng = np.random.default_rng(4)
    frames = [_noisy(_background(), rng) for _ in range(5)]
    for i in range(20):
        gate.update(frames[i % 5], i / FPS)
    n = 100
    start = time.perf_counter()
    for i in range(n):
        gate.update(frames[i % 5], (20 + i) / FPS)
    per_frame_ms = (time.perf_counter() - start) * 1000 / n
    assert per_frame_ms < 15, per_frame_ms


# ------------------------------------------------------------ InferenceScheduler


def test_scheduler_follows_gate_without_target() -> None:
    from smoking_counter.motion_gate import InferenceScheduler

    s = InferenceScheduler(hold_s=1.0)
    assert s.should_infer(True, 0.0)
    assert not s.should_infer(False, 0.1)


def test_scheduler_keeps_inferring_while_target_visible() -> None:
    from smoking_counter.motion_gate import InferenceScheduler

    s = InferenceScheduler(hold_s=1.0)
    s.observe(True, 5.0)  # hand near the face, then the scene goes still
    t = 5.0
    for _ in range(30):  # 2 s of a still hand at the mouth
        t += 1 / FPS
        assert s.should_infer(False, t)
        s.observe(True, t)
    s.observe(False, t + 0.1)  # hand left the face
    assert s.should_infer(False, t + 1.0)  # still within hold
    assert not s.should_infer(False, t + 1.2)


def test_scheduler_always_and_reset() -> None:
    from smoking_counter.motion_gate import InferenceScheduler

    assert InferenceScheduler(always=True).should_infer(False, 0.0)
    s = InferenceScheduler(hold_s=1.0)
    s.observe(True, 0.0)
    s.reset()
    assert not s.should_infer(False, 0.5)
    with pytest.raises(ValueError):
        InferenceScheduler(hold_s=-1)
