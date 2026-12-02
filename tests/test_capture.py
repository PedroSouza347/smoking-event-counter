"""Tests for smoking_counter.capture.

Live-stream behavior is tested with a fake capture object, so no camera or
network is needed. File mode is tested with a short video generated in a
temporary directory.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from smoking_counter.capture import FrameSource, default_capture_factory, is_stream_url


class FakeStream:
    """Fake ``cv2.VideoCapture`` delivering frames at a fixed rate.

    ``fail_after`` makes ``read()`` fail once that many frames were delivered,
    simulating a Wi-Fi drop. The next capture opened by the factory works again.
    """

    def __init__(self, fps: float = 100.0, fail_after: int | None = None) -> None:
        self.period = 1.0 / fps
        self.fail_after = fail_after
        self.count = 0
        self.opened = True

    def isOpened(self) -> bool:  # noqa: N802
        return self.opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        time.sleep(self.period)
        if self.fail_after is not None and self.count >= self.fail_after:
            return False, None
        self.count += 1
        img = np.full((48, 64, 3), self.count % 256, dtype=np.uint8)
        return True, img

    def release(self) -> None:
        self.opened = False

    def get(self, prop_id: int) -> float:
        return 0.0


class FakeFactory:
    def __init__(self, streams: list[FakeStream | None], default_fps: float = 100.0) -> None:
        self.streams = list(streams)
        self.default_fps = default_fps
        self.opens = 0
        self.lock = threading.Lock()

    def __call__(self, source: str) -> FakeStream:
        with self.lock:
            self.opens += 1
            if self.streams:
                stream = self.streams.pop(0)
                if stream is None:  # simulate "cannot connect"
                    s = FakeStream()
                    s.opened = False
                    return s
                return stream
            return FakeStream(self.default_fps)


def _write_video(path: Path, frames: int, fps: float, size: tuple[int, int]) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert writer.isOpened(), "MJPG writer not available"
    for i in range(frames):
        img = np.full((size[1], size[0], 3), (i * 4) % 256, dtype=np.uint8)
        writer.write(img)
    writer.release()


def test_is_stream_url() -> None:
    assert is_stream_url("http://192.168.0.10:4747/video")
    assert is_stream_url("rtsp://192.168.0.10:8554/live")
    assert not is_stream_url("recordings/session1.mp4")


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        FrameSource("x.mp4", target_fps=0)
    with pytest.raises(ValueError):
        FrameSource("x.mp4", reconnect_interval_s=0)


# ----------------------------------------------------------------- file mode


def test_file_subsampled_to_target_fps_and_resized(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video, frames=60, fps=30.0, size=(320, 240))

    with FrameSource(str(video), target_fps=15, resolution=(160, 120)) as src:
        frames = list(src)

    assert len(frames) == 30
    assert all(f.image.shape == (120, 160, 3) for f in frames)
    assert [f.index for f in frames] == list(range(30))
    gaps = np.diff([f.timestamp for f in frames])
    assert np.allclose(gaps, 1 / 15, atol=1e-6)
    stats = src.stats
    assert stats.frames_read == 60
    assert stats.frames_dropped == 30


def test_file_keeps_all_frames_when_target_exceeds_file_fps(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video, frames=20, fps=10.0, size=(64, 48))

    with FrameSource(str(video), target_fps=30, resolution=None) as src:
        frames = list(src)

    assert len(frames) == 20
    assert frames[0].image.shape == (48, 64, 3)
    assert src.finished


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        FrameSource(str(tmp_path / "missing.mp4")).start()


# ----------------------------------------------------------------- live mode


def _collect(src: FrameSource, seconds: float) -> list:
    frames = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        frame = src.read(timeout=0.5)
        if frame is not None:
            frames.append(frame)
    return frames


def test_live_output_is_throttled_to_target_fps() -> None:
    factory = FakeFactory([], default_fps=100.0)
    with FrameSource(
        "fake://cam", target_fps=20, resolution=(32, 24), capture_factory=factory
    ) as src:
        src.read(timeout=2.0)  # wait for the connection
        frames = _collect(src, 1.5)

    # 20 fps over 1.5 s = 30 frames. Loose bounds keep the test stable on CI.
    assert 24 <= len(frames) <= 33
    assert frames[0].image.shape == (24, 32, 3)
    assert src.stats.frames_dropped > 0  # the source is faster than the output


def test_live_returns_latest_frame_not_a_backlog() -> None:
    factory = FakeFactory([], default_fps=100.0)
    with FrameSource("fake://cam", target_fps=50, resolution=None, capture_factory=factory) as src:
        src.read(timeout=2.0)
        time.sleep(0.3)  # slow consumer: about 30 frames arrive meanwhile
        frame = src.read(timeout=1.0)
        read_at = time.monotonic()

    assert frame is not None
    assert read_at - frame.timestamp < 0.1


def test_live_reconnects_after_stream_failure() -> None:
    first = FakeStream(fps=100.0, fail_after=10)
    factory = FakeFactory([first], default_fps=100.0)
    with FrameSource(
        "fake://cam",
        target_fps=30,
        resolution=None,
        reconnect_interval_s=0.1,
        stall_timeout_s=1.0,
        capture_factory=factory,
    ) as src:
        frames = _collect(src, 1.0)
        stats = src.stats

    assert stats.reconnects >= 1
    assert factory.opens >= 2
    assert stats.connected
    # Frames keep arriving after the drop (first stream only gave 10).
    assert len(frames) > 10


def test_live_retries_until_first_connection() -> None:
    factory = FakeFactory([None, None], default_fps=100.0)
    with FrameSource(
        "fake://cam",
        target_fps=30,
        resolution=None,
        reconnect_interval_s=0.05,
        capture_factory=factory,
    ) as src:
        frame = src.read(timeout=2.0)
        stats = src.stats

    assert frame is not None
    assert factory.opens == 3
    assert stats.reconnects == 0  # initial connection is not a reconnect


def test_live_read_times_out_without_frames() -> None:
    factory = FakeFactory([None] * 100)
    with FrameSource("fake://cam", reconnect_interval_s=0.05, capture_factory=factory) as src:
        start = time.monotonic()
        frame = src.read(timeout=0.3)
        elapsed = time.monotonic() - start

    assert frame is None
    assert elapsed < 1.0
    assert not src.stats.connected


def test_measured_fps_recovers_right_after_reconnect() -> None:
    # The first stream stops after 20 frames; reconnecting takes ~0.5 s.
    first = FakeStream(fps=100.0, fail_after=20)
    factory = FakeFactory([first, None], default_fps=100.0)
    with FrameSource(
        "fake://cam",
        target_fps=20,
        resolution=None,
        reconnect_interval_s=0.25,
        capture_factory=factory,
    ) as src:
        deadline = time.monotonic() + 5.0
        while src.stats.reconnects == 0 and time.monotonic() < deadline:
            src.read(timeout=0.2)
        assert src.stats.reconnects == 1
        _collect(src, 0.6)
        fps = src.stats.measured_fps

    # Without resetting the window after the outage this would be far below 20.
    assert fps >= 16


def test_failed_open_time_counts_toward_reconnect_interval() -> None:
    class SlowFailingFactory:
        def __init__(self) -> None:
            self.attempts: list[float] = []

        def __call__(self, source: str) -> FakeStream:
            self.attempts.append(time.monotonic())
            time.sleep(0.3)  # a slow, failing open
            s = FakeStream()
            s.opened = False
            return s

    factory = SlowFailingFactory()
    src = FrameSource(
        "fake://cam", reconnect_interval_s=0.5, stall_timeout_s=1.0, capture_factory=factory
    )
    src.start()
    time.sleep(1.8)
    src.stop()

    gaps = np.diff(factory.attempts)
    # Attempts start every 0.5 s, not every 0.3 + 0.5 = 0.8 s.
    assert len(gaps) >= 2
    assert np.all(gaps < 0.7)


def test_unreachable_stream_open_respects_timeout() -> None:
    # 10.255.255.1 is not routable: without an open timeout this blocks
    # for tens of seconds, which is exactly what made reconnection slow.
    factory = default_capture_factory(stall_timeout_s=1.0)
    start = time.monotonic()
    cap = factory("http://10.255.255.1:4747/video")
    elapsed = time.monotonic() - start
    cap.release()

    assert elapsed < 4.0
