"""Tests for smoking_counter.event_fsm with synthetic signal sequences."""

from __future__ import annotations

import pytest

from smoking_counter.event_fsm import FrameSignals, LightingEvent, LightingEventFSM, State

FPS = 15.0
DT = 1 / FPS


def run(fsm: LightingEventFSM, frames: list[FrameSignals]) -> list[LightingEvent]:
    events = []
    for f in frames:
        event = fsm.update(f)
        if event is not None:
            events.append(event)
    return events


def segment(
    start: float,
    seconds: float,
    distance: float | None = None,
    flame: bool = False,
    confidence: float = 0.9,
) -> list[FrameSignals]:
    n = round(seconds * FPS)
    return [
        FrameSignals(start + i * DT, distance, flame, confidence if flame else 0.0)
        for i in range(n)
    ]


def lighting(start: float) -> list[FrameSignals]:
    """Hand rises to the mouth, lighter lit for 2 s, hand goes down."""
    return (
        segment(start, 1.0, distance=1.5)
        + segment(start + 1.0, 0.5, distance=0.5)
        + segment(start + 1.5, 2.0, distance=0.6, flame=True)
        + segment(start + 3.5, 1.5, distance=2.0)
    )


def test_one_lighting_action_gives_one_event() -> None:
    fsm = LightingEventFSM()
    events = run(fsm, lighting(0.0))
    assert len(events) == 1
    e = events[0]
    assert e.flame_frames == 3  # confirmed on the third flame frame
    assert e.started_at == pytest.approx(1.0)
    assert e.min_hand_distance == pytest.approx(0.5)
    assert 0 < e.confidence <= 1
    assert fsm.state is State.COOLDOWN


def test_ten_lightings_far_apart_give_ten_events() -> None:
    fsm = LightingEventFSM(cooldown_s=5.0)
    frames = [f for k in range(10) for f in lighting(k * 10.0)]
    assert len(run(fsm, frames)) == 10


def test_two_lightings_within_cooldown_give_one_event() -> None:
    fsm = LightingEventFSM(cooldown_s=60.0)
    frames = lighting(0.0) + lighting(20.0)  # second attempt 20 s later
    assert len(run(fsm, frames)) == 1


def test_event_again_after_cooldown() -> None:
    fsm = LightingEventFSM(cooldown_s=60.0)
    frames = lighting(0.0) + lighting(70.0)
    events = run(fsm, frames)
    assert len(events) == 2
    assert events[1].timestamp > 70


def test_hand_to_mouth_without_flame_gives_no_event() -> None:
    fsm = LightingEventFSM()
    frames = []
    for k in range(10):  # drinking or eating: hand at the mouth, no flame
        frames += segment(k * 5.0, 2.0, distance=0.1) + segment(k * 5.0 + 2.0, 3.0, distance=2.0)
    assert run(fsm, frames) == []


def test_single_frame_flame_spike_gives_no_event() -> None:
    fsm = LightingEventFSM()
    frames = segment(0.0, 2.0, distance=0.3)
    frames[15] = FrameSignals(frames[15].timestamp, 0.3, True, 1.0)
    assert run(fsm, frames) == []
    assert fsm.state is State.HAND_NEAR


def test_two_separated_flame_frames_give_no_event() -> None:
    fsm = LightingEventFSM(min_flame_frames=3, max_flame_gap_s=0.5)
    frames = segment(0.0, 3.0, distance=0.3)
    for i in (5, 25):  # 1.3 s apart: two separate one-frame runs
        frames[i] = FrameSignals(frames[i].timestamp, 0.3, True, 1.0)
    assert run(fsm, frames) == []


def test_short_flame_dropouts_do_not_break_the_run() -> None:
    fsm = LightingEventFSM(min_flame_frames=3, max_flame_gap_s=0.5)
    frames = segment(0.0, 2.0, distance=0.4)
    for i in (5, 9, 13):  # every 4th frame (0.27 s gaps), like a flickering detection
        frames[i] = FrameSignals(frames[i].timestamp, 0.4, True, 0.8)
    assert len(run(fsm, frames)) == 1


def test_flame_without_hand_near_gives_no_event() -> None:
    fsm = LightingEventFSM()
    frames = segment(0.0, 3.0, distance=2.5, flame=True)  # e.g. a candle near the face
    assert run(fsm, frames) == []
    assert fsm.state is State.CANDIDATE


def test_hand_near_long_before_flame_gives_no_event() -> None:
    fsm = LightingEventFSM(event_window_s=3.0)
    frames = segment(0.0, 1.0, distance=0.3) + segment(1.0, 4.0, distance=None)
    frames += segment(5.0, 1.0, distance=None, flame=True)  # hand lost, 4 s later a flame
    assert run(fsm, frames) == []


def test_flame_first_then_hand_within_window() -> None:
    fsm = LightingEventFSM(event_window_s=3.0)
    frames = segment(0.0, 1.0, distance=None, flame=True) + segment(1.0, 1.0, distance=0.5)
    events = run(fsm, frames)
    assert len(events) == 1
    assert events[0].started_at == pytest.approx(0.0)


def test_hand_distance_threshold() -> None:
    frames = segment(0.0, 2.0, distance=0.9, flame=True)
    assert len(run(LightingEventFSM(max_hand_distance=1.0), frames)) == 1
    assert run(LightingEventFSM(max_hand_distance=0.6), frames) == []


def test_states() -> None:
    fsm = LightingEventFSM(cooldown_s=10.0)
    fsm.update(FrameSignals(0.0, None))
    assert fsm.state is State.IDLE
    fsm.update(FrameSignals(0.1, 0.4))
    assert fsm.state is State.HAND_NEAR
    fsm.update(FrameSignals(0.2, 0.4, True, 0.9))
    assert fsm.state is State.CANDIDATE
    fsm.update(FrameSignals(0.3, 0.4, True, 0.9))
    assert fsm.update(FrameSignals(0.4, 0.4, True, 0.9)) is not None
    assert fsm.state is State.COOLDOWN
    assert fsm.update(FrameSignals(5.0, 0.4, True, 0.9)) is None
    assert fsm.state is State.COOLDOWN
    fsm.update(FrameSignals(10.5, None))
    assert fsm.state is State.IDLE
    fsm.update(FrameSignals(20.0, 0.4))
    assert fsm.state is State.HAND_NEAR
    fsm.update(FrameSignals(24.0, None))  # window expired
    assert fsm.state is State.IDLE


def test_confidence_grows_with_better_signals() -> None:
    weak = run(LightingEventFSM(), segment(0.0, 1.0, distance=0.9, flame=True, confidence=0.3))
    strong = run(LightingEventFSM(), segment(0.0, 1.0, distance=0.1, flame=True, confidence=1.0))
    assert weak[0].confidence < strong[0].confidence


def test_reset_clears_cooldown() -> None:
    fsm = LightingEventFSM(cooldown_s=60.0)
    assert len(run(fsm, lighting(0.0))) == 1
    fsm.reset()
    assert len(run(fsm, lighting(10.0))) == 1
    assert fsm.events_emitted == 1  # reset also clears the counter


def test_zero_cooldown() -> None:
    fsm = LightingEventFSM(cooldown_s=0.0)
    assert len(run(fsm, lighting(0.0) + lighting(6.0))) >= 2
    assert fsm.state is not State.COOLDOWN


@pytest.mark.parametrize(
    "kwargs",
    [
        {"event_window_s": 0},
        {"cooldown_s": -1},
        {"min_flame_frames": 0},
        {"max_flame_gap_s": 0},
        {"max_hand_distance": 0},
    ],
)
def test_invalid_arguments(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        LightingEventFSM(**kwargs)
