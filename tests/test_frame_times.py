"""Tests for real frame times: recordings of a stream slower than its nominal rate."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from conftest import FPS, FakeDetector, write_video
from smoking_counter.calibration import Grid, extract_track, load_or_extract, replay
from smoking_counter.capture import FrameSource
from smoking_counter.config import Config, load_config
from smoking_counter.evaluation import run_recording, video_duration
from smoking_counter.frame_times import (
    FrameTimes,
    FrameTimesWriter,
    load_frame_times,
    times_path,
)

T0 = 1_764_712_490.0


def _write_times(video: Path, times: Sequence[float]) -> None:
    writer = FrameTimesWriter(times_path(video))
    for t in times:
        writer.write(1000.0 + t, T0 + t)  # a monotonic clock does not start at 0
    writer.close()


@pytest.fixture
def slow_video(tmp_path: Path) -> Path:
    """20 s of video recorded at half the nominal rate, so 40 s of real time.

    The flames are 9 s apart in the video and 18 s apart in reality.
    """
    video = write_video(tmp_path / "s1.avi", 20.0, [(5.0, 7.0), (14.0, 16.0)])
    _write_times(video, [2 * i / FPS for i in range(300)])
    return video


@pytest.fixture
def config(tmp_path: Path) -> Config:
    path = tmp_path / "eval.yaml"
    path.write_text("events:\n  cooldown_s: 15\n", encoding="utf-8")
    return load_config(path)


def test_times_file_name() -> None:
    assert times_path("rec/session_1_x.mp4") == Path("rec/session_1_x.times.csv")


def test_video_position_after_a_dropout() -> None:
    times = FrameTimes((0.0, 0.1, 5.0, 5.1), fps=10.0)
    assert times.duration_s == pytest.approx(5.2)
    assert times.video_position(5.0) == pytest.approx(0.2)
    assert times.video_position(3.0) == pytest.approx(0.1)  # during the gap: last frame before it
    assert times.video_position(-1.0) == 0.0


def test_file_source_uses_the_recorded_times(slow_video: Path) -> None:
    with FrameSource(str(slow_video), target_fps=15) as src:
        frames = list(src)
    assert len(frames) == 300  # subsampling follows the frame rate, so nothing is skipped
    assert frames[150].timestamp == pytest.approx(20.0, abs=1e-3)
    assert src.file_duration_s == pytest.approx(40.0, abs=0.1)
    assert video_duration(slow_video) == pytest.approx(40.0, abs=0.1)


def test_offline_run_applies_the_cooldown_in_real_time(slow_video: Path, config: Config) -> None:
    result = run_recording(slow_video, config, FakeDetector)
    # Predictions are video positions, like the labels.
    assert [p.time for p in result.predictions] == pytest.approx([5.1, 14.1], abs=0.2)
    assert result.duration_s == pytest.approx(40.0, abs=0.1)

    # Without the real times, the second lighting falls inside the cooldown.
    times_path(slow_video).unlink()
    result = run_recording(slow_video, config, FakeDetector)
    assert [p.time for p in result.predictions] == pytest.approx([5.1], abs=0.2)
    assert result.duration_s == pytest.approx(20.0)


def test_replay_matches_the_pipeline_with_real_times(slow_video: Path, config: Config) -> None:
    track = extract_track(slow_video, config, [{}], FakeDetector)
    expected = run_recording(slow_video, config, FakeDetector).predictions
    assert len(expected) == 2
    assert replay(track, "{}", config) == list(expected)
    assert track.duration_s == pytest.approx(40.0, abs=0.1)


def test_cached_track_depends_on_the_times_file(
    slow_video: Path, config: Config, tmp_path: Path
) -> None:
    settings = Grid.from_dict({}, config).flame_settings()
    cache = tmp_path / "cache"
    with_times = load_or_extract(slow_video, config, settings, FakeDetector, cache)
    times_path(slow_video).unlink()
    without = load_or_extract(slow_video, config, settings, FakeDetector, cache)
    assert with_times.duration_s == pytest.approx(40.0, abs=0.1)
    assert without.duration_s == pytest.approx(20.0)


@pytest.mark.parametrize(
    "content",
    [
        "time_s,local_time\n0.0,x\n0.1,x\n",  # fewer rows than frames
        "time_s,local_time\n0.0,x\n0.2,x\n0.1,x\n",  # backwards
        "time_s,local_time\n0.0,x\nnan,x\n0.2,x\n",
        "time_s,local_time\n0.0,x\noops,x\n0.2,x\n",
        "wrong,header\n1,2\n1,2\n1,2\n",
        "",
    ],
)
def test_unusable_times_are_reported_and_ignored(
    tmp_path: Path, content: str, caplog: pytest.LogCaptureFixture
) -> None:
    video = tmp_path / "s1.mp4"
    times_path(video).write_text(content, encoding="utf-8")
    assert load_frame_times(video, frames=3, fps=15.0) is None
    assert "using the frame rate" in caplog.text


def test_two_frames_in_the_same_clock_step_are_accepted(tmp_path: Path) -> None:
    video = tmp_path / "s1.mp4"
    _write_times(video, [0.0, 0.1, 0.1, 0.2])
    times = load_frame_times(video, frames=4, fps=15.0)
    assert times is not None
    assert times.times == pytest.approx([0.0, 0.1, 0.1, 0.2])
    assert times.video_position(times.times[1]) == pytest.approx(2 / 15)


def test_no_times_file_is_not_a_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    assert load_frame_times(tmp_path / "old.mp4", frames=3, fps=15.0) is None
    assert not caplog.records
