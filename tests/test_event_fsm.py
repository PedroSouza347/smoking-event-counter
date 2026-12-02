"""Tests for smoking_counter.event_fsm with synthetic signal sequences.

Time is injected through the frame timestamps, so every test is deterministic
and runs in milliseconds. ``signals`` comes from conftest.py.
"""

from __future__ import annotations

import pytest

from smoking_counter.event_fsm import FrameSignals, LightingEventFSM, State

# ----------------------------------------------------- one action, one event


def test_one_lighting_action_gives_exactly_one_event(signals) -> None:
    fsm = LightingEventFSM()
    events = signals.run(fsm, signals.lighting(0.0))
    assert len(events) == 1
    e = events[0]
    assert e.flame_frames == 3  # confirmed on the third flame frame
    assert e.timestamp == pytest.approx(1.5 + 2 / 15)
    assert e.started_at == pytest.approx(1.0)
    assert e.min_hand_distance == pytest.approx(0.5)
    assert e.max_flame_confidence == pytest.approx(0.9)
    assert 0 < e.confidence <= 1
    assert fsm.state is State.COOLDOWN
    assert fsm.events_emitted == 1


def test_long_flame_still_gives_one_event(signals) -> None:
    fsm = LightingEventFSM(cooldown_s=60.0)
    frames = signals.segment(0.0, 1.0, distance=0.4) + signals.segment(
        1.0, 20.0, distance=0.4, flame=True
    )
    assert len(signals.run(fsm, frames)) == 1


def test_ten_lightings_far_apart_give_ten_events(signals) -> None:
    fsm = LightingEventFSM(cooldown_s=5.0)
    frames = [f for k in range(10) for f in signals.lighting(k * 10.0)]
    assert len(signals.run(fsm, frames)) == 10


# ---------------------------------------------------------------- cooldown


def test_two_actions_within_cooldown_give_one_event(signals) -> None:
    fsm = LightingEventFSM(cooldown_s=60.0)
    frames = signals.lighting(0.0) + signals.lighting(20.0)  # second attempt 20 s later
    assert len(signals.run(fsm, frames)) == 1


def test_two_actions_separated_by_more_than_cooldown_give_two_events(signals) -> None:
    fsm = LightingEventFSM(cooldown_s=60.0)
    events = signals.run(fsm, signals.lighting(0.0) + signals.lighting(70.0))
    assert len(events) == 2
    assert events[1].timestamp - events[0].timestamp > 60


def test_cooldown_ends_exactly_at_cooldown_s(signals) -> None:
    fsm = LightingEventFSM(cooldown_s=10.0, min_flame_frames=1)
    first = fsm.update(FrameSignals(0.0, 0.3, True, 1.0))
    assert first is not None
    assert fsm.update(FrameSignals(9.99, 0.3, True, 1.0)) is None
    assert fsm.update(FrameSignals(10.0, 0.3, True, 1.0)) is not None


def test_zero_cooldown(signals) -> None:
    fsm = LightingEventFSM(cooldown_s=0.0)
    assert len(signals.run(fsm, signals.lighting(0.0) + signals.lighting(6.0))) >= 2
    assert fsm.state is not State.COOLDOWN


# -------------------------------------------------------------- debouncing


def test_single_frame_flame_spike_gives_no_event(signals) -> None:
    fsm = LightingEventFSM()
    frames = signals.segment(0.0, 2.0, distance=0.3)
    frames[15] = FrameSignals(frames[15].timestamp, 0.3, True, 1.0)
    assert signals.run(fsm, frames) == []
    assert fsm.state is State.HAND_NEAR


def test_two_separated_flame_frames_give_no_event(signals) -> None:
    fsm = LightingEventFSM(min_flame_frames=3, max_flame_gap_s=0.5)
    frames = signals.segment(0.0, 3.0, distance=0.3)
    for i in (5, 25):  # 1.3 s apart: two separate one-frame runs
        frames[i] = FrameSignals(frames[i].timestamp, 0.3, True, 1.0)
    assert signals.run(fsm, frames) == []


def test_short_flame_dropouts_do_not_break_the_run(signals) -> None:
    fsm = LightingEventFSM(min_flame_frames=3, max_flame_gap_s=0.5)
    frames = signals.segment(0.0, 2.0, distance=0.4)
    for i in (5, 9, 13):  # every 4th frame (0.27 s gaps), like a flickering detection
        frames[i] = FrameSignals(frames[i].timestamp, 0.4, True, 0.8)
    assert len(signals.run(fsm, frames)) == 1


def test_gap_longer_than_max_gap_restarts_the_run(signals) -> None:
    fsm = LightingEventFSM(min_flame_frames=3, max_flame_gap_s=0.5)
    flame = [(0.0, True), (0.1, True), (0.7, True), (0.8, True)]  # 2 + 2 frames, 0.6 s apart
    events = [fsm.update(FrameSignals(t, 0.3, f, 1.0)) for t, f in flame]
    assert events == [None, None, None, None]
    assert fsm.update(FrameSignals(0.9, 0.3, True, 1.0)) is not None  # third frame of run 2


def test_min_flame_frames_parameter(signals) -> None:
    frames = signals.segment(0.0, 0.5, distance=0.3, flame=True)  # 7 or 8 frames
    assert len(signals.run(LightingEventFSM(min_flame_frames=5), frames)) == 1
    assert signals.run(LightingEventFSM(min_flame_frames=10), frames) == []


# ----------------------------------------------------- co-occurrence window


def test_hand_to_mouth_without_flame_gives_no_event(signals) -> None:
    fsm = LightingEventFSM()
    frames = []
    for k in range(10):  # drinking or eating: hand at the mouth, no flame
        frames += signals.segment(k * 5.0, 2.0, distance=0.1)
        frames += signals.segment(k * 5.0 + 2.0, 3.0, distance=2.0)
    assert signals.run(fsm, frames) == []


def test_flame_without_hand_near_gives_no_event(signals) -> None:
    fsm = LightingEventFSM()
    frames = signals.segment(0.0, 3.0, distance=2.5, flame=True)  # e.g. a candle near the face
    assert signals.run(fsm, frames) == []
    assert fsm.state is State.CANDIDATE


def test_flame_without_any_hand_gives_no_event(signals) -> None:
    fsm = LightingEventFSM()
    assert signals.run(fsm, signals.segment(0.0, 3.0, distance=None, flame=True)) == []


def test_hand_near_long_before_flame_gives_no_event(signals) -> None:
    fsm = LightingEventFSM(event_window_s=3.0)
    frames = signals.segment(0.0, 1.0, distance=0.3) + signals.segment(1.0, 4.0, distance=None)
    frames += signals.segment(5.0, 1.0, distance=None, flame=True)  # hand lost, 4 s later a flame
    assert signals.run(fsm, frames) == []


def test_hand_near_shortly_before_flame_gives_event(signals) -> None:
    fsm = LightingEventFSM(event_window_s=3.0)
    frames = signals.segment(0.0, 1.0, distance=0.3) + signals.segment(1.0, 2.0, distance=None)
    frames += signals.segment(3.0, 1.0, distance=None, flame=True)  # 2 s after the hand
    assert len(signals.run(fsm, frames)) == 1


def test_flame_first_then_hand_within_window(signals) -> None:
    fsm = LightingEventFSM(event_window_s=3.0)
    frames = signals.segment(0.0, 1.0, distance=None, flame=True)
    frames += signals.segment(1.0, 1.0, distance=0.5)
    events = signals.run(fsm, frames)
    assert len(events) == 1
    assert events[0].started_at == pytest.approx(0.0)


def test_flame_long_before_hand_gives_no_event(signals) -> None:
    fsm = LightingEventFSM(event_window_s=3.0)
    frames = signals.segment(0.0, 1.0, distance=None, flame=True)
    frames += signals.segment(1.0, 4.0, distance=None)
    frames += signals.segment(5.0, 1.0, distance=0.5)  # hand arrives 4 s after the flame
    assert signals.run(fsm, frames) == []
    assert fsm.state is State.HAND_NEAR


def test_hand_distance_threshold(signals) -> None:
    frames = signals.segment(0.0, 2.0, distance=0.9, flame=True)
    assert len(signals.run(LightingEventFSM(max_hand_distance=1.0), frames)) == 1
    assert signals.run(LightingEventFSM(max_hand_distance=0.6), frames) == []


# ---------------------------------------------------------- states, scoring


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


def test_confidence_grows_with_better_signals(signals) -> None:
    weak = signals.segment(0.0, 1.0, distance=0.9, flame=True, confidence=0.3)
    strong = signals.segment(0.0, 1.0, distance=0.1, flame=True, confidence=1.0)
    (w,) = signals.run(LightingEventFSM(), weak)
    (s,) = signals.run(LightingEventFSM(), strong)
    assert w.confidence < s.confidence
    assert 0 <= w.confidence <= 1 and 0 <= s.confidence <= 1


def test_reset_clears_cooldown(signals) -> None:
    fsm = LightingEventFSM(cooldown_s=60.0)
    assert len(signals.run(fsm, signals.lighting(0.0))) == 1
    fsm.reset()
    assert fsm.state is State.IDLE
    assert len(signals.run(fsm, signals.lighting(10.0))) == 1
    assert fsm.events_emitted == 1  # reset also clears the counter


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
