"""Per-frame detection pipeline shared by ``run`` and ``evaluate``.

One :class:`Pipeline` turns frames into lighting events:

1. motion gate and inference scheduler (skip static frames),
2. hand and face landmarks,
3. hand-to-mouth proximity,
4. flame detection in the region around the mouth and hands,
5. the lighting-event state machine.

The live ``run`` command and the offline ``evaluate`` command both use this
class, so an evaluation measures exactly the logic that runs live.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from smoking_counter.event_fsm import FrameSignals, LightingEvent, LightingEventFSM
from smoking_counter.features import ProximityFeature, ProximityTracker
from smoking_counter.flame import FlameDetector, FlameResult, flame_roi
from smoking_counter.landmarks import FrameLandmarks
from smoking_counter.motion_gate import GateResult, InferenceScheduler, MotionGate

if TYPE_CHECKING:
    from smoking_counter.config import Config


class Detector(Protocol):
    """Anything that finds hands and a face in a frame (MediaPipe, or a fake in tests)."""

    def detect(self, image: np.ndarray, timestamp: float) -> FrameLandmarks: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class FrameOutput:
    """What the pipeline computed for one frame."""

    gate: GateResult
    gate_ms: float
    landmarks: FrameLandmarks | None
    """None when landmark detection did not run on this frame."""
    feature: ProximityFeature | None
    flame: FlameResult | None
    event: LightingEvent | None
    by_hand: bool
    """True when inference ran only because a hand was near the face (gate closed)."""


def build_flame_detector(config: Config) -> FlameDetector:
    fl = config.flame
    return FlameDetector(
        hsv_ranges=[(r.lower, r.upper) for r in fl.hsv_ranges],
        min_blob_area=fl.min_blob_area,
        max_blob_area=fl.max_blob_area,
        core_value=fl.core_value,
        min_peak_value=fl.min_peak_value,
        min_color_fraction=fl.min_color_fraction,
        min_fill_ratio=fl.min_fill_ratio,
    )


def build_proximity(config: Config) -> ProximityTracker:
    fe = config.features
    return ProximityTracker(
        threshold=fe.hand_to_mouth_threshold,
        window=fe.smoothing_window,
        hysteresis=fe.hysteresis,
        face_memory_s=fe.face_memory_s,
    )


def build_fsm(config: Config) -> LightingEventFSM:
    ev = config.events
    return LightingEventFSM(
        event_window_s=ev.event_window_s,
        cooldown_s=ev.cooldown_s,
        min_flame_frames=ev.min_flame_frames,
        max_flame_gap_s=ev.max_flame_gap_s,
        max_hand_distance=ev.max_hand_distance,
    )


class Pipeline:
    """Frames in, lighting events out.

    Args:
        config: Validated configuration.
        detector: Landmark detector, or None to run the motion gate only.
        always_infer: Run landmark detection on every frame (ignore the gate).
    """

    def __init__(
        self, config: Config, detector: Detector | None = None, always_infer: bool = False
    ) -> None:
        mg = config.motion_gate
        self.config = config
        self.detector = detector
        self.gate = MotionGate(method=mg.method, threshold=mg.motion_threshold, hold_s=mg.hold_s)
        self.scheduler = InferenceScheduler(hold_s=mg.hold_s, always=always_infer)
        self.proximity = build_proximity(config)
        self.flame_detector = build_flame_detector(config)
        self.fsm = build_fsm(config)

    def reconnected(self) -> None:
        """The scene may have changed while the stream was down: relearn it.

        The state machine is not reset, so a cooldown survives a reconnect.
        """
        self.gate.reset()
        self.scheduler.reset()
        self.proximity.reset()

    def process(self, image: np.ndarray, timestamp: float) -> FrameOutput:
        t0 = time.perf_counter()
        gate = self.gate.update(image, timestamp)
        gate_ms = (time.perf_counter() - t0) * 1000
        if self.detector is None or not self.scheduler.should_infer(gate.is_open, timestamp):
            return FrameOutput(gate, gate_ms, None, None, None, None, False)

        by_hand = not gate.is_open and not self.scheduler.always
        landmarks = self.detector.detect(image, timestamp)
        self.scheduler.observe(landmarks.hand_near_face(), timestamp)
        feature = self.proximity.update(landmarks)
        fl = self.config.flame
        roi = flame_roi(
            feature.face,
            landmarks.hands,
            (image.shape[1], image.shape[0]),
            mouth_face_widths=fl.roi_face_widths,
            hand_margin_face_widths=fl.hand_margin_face_widths,
        )
        flame = self.flame_detector.detect(image, roi)
        event = self.fsm.update(
            FrameSignals(timestamp, feature.smoothed, flame.present, flame.confidence)
        )
        return FrameOutput(gate, gate_ms, landmarks, feature, flame, event, by_hand)
