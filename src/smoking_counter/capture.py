"""Video capture from a phone camera stream.

Reads frames from an HTTP/MJPEG or RTSP URL exposed by a phone app such as
DroidCam or IP Webcam, or from a local video file for offline testing.

Two modes are supported, chosen from the source string:

* **Live stream** (the source contains ``://``). A background thread reads
  frames as fast as the stream delivers them and keeps only the latest one,
  so latency does not build up when processing is slower than the camera.
  Output is throttled to ``target_fps``. When no frame arrives for
  ``stall_timeout_s`` or the stream fails, the capture is released and
  reopened every ``reconnect_interval_s`` until it recovers.
* **Local file** (any other source). Frames are read synchronously and
  subsampled to ``target_fps`` using the file's own frame rate, so every run
  over the same file yields the same frames. No frames are dropped because of
  processing speed. The source ends at end of file. When the recorder saved
  the real frame times next to the video (:mod:`smoking_counter.frame_times`),
  they are the frame timestamps; otherwise the position in the video is.

Frames are kept in memory only. This module never writes images to disk.
"""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from smoking_counter.frame_times import FrameTimes, load_frame_times

logger = logging.getLogger(__name__)


class VideoCaptureLike(Protocol):
    """Subset of the ``cv2.VideoCapture`` interface used by this module."""

    def isOpened(self) -> bool: ...  # noqa: N802 - mirrors the OpenCV API

    def read(self) -> tuple[bool, np.ndarray | None]: ...

    def release(self) -> None: ...

    def get(self, prop_id: int) -> float: ...


CaptureFactory = Callable[[str], VideoCaptureLike]


@dataclass(frozen=True)
class Frame:
    """A single frame delivered to the pipeline."""

    image: np.ndarray
    """BGR image resized to the configured resolution."""
    index: int
    """Sequential index of emitted frames, starting at 0."""
    timestamp: float
    """Capture time in seconds. Monotonic clock for live streams,
    seconds since the first frame for files."""
    wall_time: float
    """Wall-clock capture time (``time.time()``). Equals ``timestamp`` for files."""


@dataclass(frozen=True)
class CaptureStats:
    """Counters describing capture health."""

    frames_read: int
    """Frames decoded from the source."""
    frames_emitted: int
    """Frames returned to the caller."""
    frames_dropped: int
    """Frames decoded but never returned (overwritten or subsampled away)."""
    reconnects: int
    """Successful reconnections after a failure or stall."""
    measured_fps: float
    """Output rate over the last few seconds."""
    connected: bool


def is_stream_url(source: str) -> bool:
    """Return True when ``source`` is a network stream rather than a file path."""
    return "://" in source


def default_capture_factory(stall_timeout_s: float) -> CaptureFactory:
    """Build a factory that opens sources with ``cv2.VideoCapture``.

    For network streams the FFmpeg open/read timeouts are set so a dropped
    connection does not block a read for tens of seconds.
    """
    timeout_ms = int(stall_timeout_s * 1000)

    def factory(source: str) -> VideoCaptureLike:
        if not is_stream_url(source):
            return cv2.VideoCapture(source)
        if source.lower().startswith("rtsp://"):
            # RTSP over TCP is more robust than UDP on home Wi-Fi.
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            timeout_ms,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            timeout_ms,
        ]
        # Only the FFmpeg backend honors these timeouts. Do not fall back to
        # other backends: they can block for 10+ s while the network is down.
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)

    return factory


def _resize(image: np.ndarray, resolution: tuple[int, int] | None) -> np.ndarray:
    if resolution is None:
        return image
    width, height = resolution
    if image.shape[1] == width and image.shape[0] == height:
        return image
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


class FrameSource:
    """Rate-limited frame source for phone camera streams and video files.

    Use as a context manager or call :meth:`start` and :meth:`stop`::

        with FrameSource("http://192.168.0.10:4747/video", target_fps=15) as src:
            for frame in src:
                process(frame.image)
    """

    def __init__(
        self,
        source: str,
        target_fps: float = 15.0,
        resolution: tuple[int, int] | None = (640, 480),
        reconnect_interval_s: float = 2.0,
        stall_timeout_s: float = 3.0,
        capture_factory: CaptureFactory | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if target_fps <= 0:
            raise ValueError("target_fps must be positive")
        if reconnect_interval_s <= 0 or stall_timeout_s <= 0:
            raise ValueError("reconnect_interval_s and stall_timeout_s must be positive")
        self.source = source
        self.target_fps = float(target_fps)
        self.resolution = resolution
        self.reconnect_interval_s = reconnect_interval_s
        self.stall_timeout_s = stall_timeout_s
        self.is_live = is_stream_url(source)
        self._factory = capture_factory or default_capture_factory(stall_timeout_s)
        self._clock = clock

        self._lock = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: VideoCaptureLike | None = None

        # Latest frame state (live mode).
        self._latest: np.ndarray | None = None
        self._latest_seq = 0
        self._latest_time = 0.0
        self._latest_wall = 0.0
        self._last_emitted_seq = 0
        self._last_frame_time = 0.0
        self._connected = False

        # File mode state.
        self._file_fps = 0.0
        self._file_times: FrameTimes | None = None
        self._file_pos = 0
        self._next_file_time = 0.0
        self._finished = False

        # Output pacing and stats.
        self._next_emit = 0.0
        self._frames_read = 0
        self._frames_emitted = 0
        self._reconnects = 0
        self._emit_times: deque[float] = deque(maxlen=60)

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> FrameSource:
        """Open the source. For live streams this starts the reader thread."""
        if self.is_live:
            if self._thread is None:
                self._stop.clear()
                self._thread = threading.Thread(
                    target=self._reader_loop, name="frame-reader", daemon=True
                )
                self._thread.start()
        else:
            self._open_file()
        return self

    def stop(self) -> None:
        """Stop reading and release the underlying capture."""
        self._stop.set()
        with self._lock:
            self._lock.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=self.stall_timeout_s + 2.0)
            self._thread = None
        self._release()

    def __enter__(self) -> FrameSource:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    def __iter__(self) -> Iterator[Frame]:
        while not self._stop.is_set():
            frame = self.read(timeout=self.stall_timeout_s)
            if frame is not None:
                yield frame
            elif self.finished:
                return

    @property
    def finished(self) -> bool:
        """True when a file source has reached its end or the source was stopped."""
        return self._stop.is_set() or self._finished

    @property
    def file_fps(self) -> float:
        """Frame rate of a local file once opened (0 for live streams)."""
        return self._file_fps

    @property
    def file_times(self) -> FrameTimes | None:
        """Real frame times of a recording, or None when the file has none."""
        return self._file_times

    @property
    def file_duration_s(self) -> float:
        """Time covered by a file once it was read to the end (0 for live streams)."""
        if self._file_times is not None:
            return self._file_times.duration_s
        return self._frames_read / self._file_fps if self._file_fps > 0 else 0.0

    @property
    def stats(self) -> CaptureStats:
        with self._lock:
            times = list(self._emit_times)
            fps = 0.0
            if len(times) >= 2 and times[-1] > times[0]:
                fps = (len(times) - 1) / (times[-1] - times[0])
            return CaptureStats(
                frames_read=self._frames_read,
                frames_emitted=self._frames_emitted,
                frames_dropped=max(0, self._frames_read - self._frames_emitted),
                reconnects=self._reconnects,
                measured_fps=fps,
                connected=self._connected,
            )

    # ---------------------------------------------------------------------- read

    def read(self, timeout: float | None = None) -> Frame | None:
        """Return the next frame, or None on timeout or end of file."""
        if self.is_live:
            return self._read_live(timeout)
        return self._read_file()

    def _read_live(self, timeout: float | None) -> Frame | None:
        deadline = None if timeout is None else self._clock() + timeout
        # Pace output to target_fps.
        now = self._clock()
        if now < self._next_emit:
            wait = self._next_emit - now
            if deadline is not None and now + wait > deadline:
                self._stop.wait(max(0.0, deadline - now))
                return None
            self._stop.wait(wait)
        with self._lock:
            while self._latest_seq == self._last_emitted_seq and not self._stop.is_set():
                remaining = None if deadline is None else deadline - self._clock()
                if remaining is not None and remaining <= 0:
                    return None
                self._lock.wait(remaining)
            if self._stop.is_set() or self._latest is None:
                return None
            self._last_emitted_seq = self._latest_seq
            image, ts, wall = self._latest, self._latest_time, self._latest_wall
        return self._emit(image, ts, wall)

    def _emit(self, image: np.ndarray, ts: float, wall: float) -> Frame:
        now = self._clock()
        period = 1.0 / self.target_fps
        # Keep a steady cadence, but restart it after a gap (stall, slow consumer)
        # instead of bursting to catch up.
        if self._next_emit == 0.0 or now - self._next_emit > period:
            self._next_emit = now + period
        else:
            self._next_emit += period
        with self._lock:
            frame = Frame(
                image=_resize(image, self.resolution),
                index=self._frames_emitted,
                timestamp=ts,
                wall_time=wall,
            )
            self._frames_emitted += 1
            self._emit_times.append(now)
        return frame

    # ---------------------------------------------------------------- live mode

    def _open_live(self) -> bool:
        cap = self._factory(self.source)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            return False
        self._cap = cap
        return True

    def _release(self) -> None:
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:  # pragma: no cover - defensive
                logger.debug("Error releasing capture", exc_info=True)
        with self._lock:
            self._connected = False

    def _reader_loop(self) -> None:
        ever_connected = False
        while not self._stop.is_set():
            if self._cap is None:
                attempt_start = self._clock()
                if not self._open_live():
                    # Attempts start every reconnect_interval_s; time spent
                    # inside a failed open counts toward that interval.
                    wait = max(0.0, self.reconnect_interval_s - (self._clock() - attempt_start))
                    logger.warning("Cannot open stream %s; retrying in %.1f s", self.source, wait)
                    self._stop.wait(wait)
                    continue
                with self._lock:
                    self._connected = True
                    self._last_frame_time = self._clock()
                    # Do not let the outage drag down the measured FPS.
                    self._emit_times.clear()
                    if ever_connected:
                        self._reconnects += 1
                        logger.info("Stream reconnected (%d reconnects)", self._reconnects)
                    else:
                        logger.info("Stream connected: %s", self.source)
                ever_connected = True

            ok, image = self._cap.read()
            now = self._clock()
            if ok and image is not None:
                with self._lock:
                    self._latest = image
                    self._latest_seq += 1
                    self._latest_time = now
                    self._latest_wall = time.time()
                    self._last_frame_time = now
                    self._frames_read += 1
                    self._lock.notify_all()
                continue

            # With FFmpeg read timeouts set, a dropped connection makes read()
            # return False after at most stall_timeout_s.
            stalled_s = now - self._last_frame_time
            logger.warning(
                "Stream read failed after %.1f s without frames; reconnecting", stalled_s
            )
            self._release()
            self._stop.wait(self.reconnect_interval_s)

    # ---------------------------------------------------------------- file mode

    def _open_file(self) -> None:
        if self._cap is not None:
            return
        cap = self._factory(self.source)
        if cap is None or not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video file: {self.source}")
        self._cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS)
        self._file_fps = fps if fps and fps > 0 else self.target_fps
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._file_times = load_frame_times(self.source, frames, self._file_fps)
        self._file_pos = 0
        self._next_file_time = 0.0
        self._finished = False
        self._connected = True

    def _read_file(self) -> Frame | None:
        if self._cap is None:
            if self._finished:
                return None
            self._open_file()
        period = 1.0 / self.target_fps
        while self._cap is not None:
            ok, image = self._cap.read()
            if not ok or image is None:
                self._finished = True
                self._release()
                return None
            index, position = self._file_pos, self._file_pos / self._file_fps
            self._file_pos += 1
            with self._lock:
                self._frames_read += 1
            # Small epsilon avoids skipping frames due to float rounding.
            if position + 1e-6 >= self._next_file_time:
                self._next_file_time += period
                if self._next_file_time <= position:
                    self._next_file_time = position + period
                times = self._file_times
                if times is not None and index < len(times.times):
                    return self._emit_file(image, times.times[index])
                return self._emit_file(image, position)
        return None

    def _emit_file(self, image: np.ndarray, ts: float) -> Frame:
        with self._lock:
            frame = Frame(
                image=_resize(image, self.resolution),
                index=self._frames_emitted,
                timestamp=ts,
                wall_time=ts,
            )
            self._frames_emitted += 1
            self._emit_times.append(ts)
        return frame


def _main(argv: list[str] | None = None) -> int:
    """Manual check: read a stream for a while and print capture statistics.

    Example::

        python -m smoking_counter.capture http://192.168.0.10:4747/video --seconds 60

    No frames are saved.
    """
    parser = argparse.ArgumentParser(
        description="Read a stream and print capture statistics. No frames are saved."
    )
    parser.add_argument("source", help="Stream URL or video file path")
    parser.add_argument("--fps", type=float, default=15.0, help="Target output FPS")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seconds", type=float, default=30.0, help="How long to run")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    start = time.monotonic()
    last_report = start
    with FrameSource(args.source, args.fps, (args.width, args.height)) as src:
        while time.monotonic() - start < args.seconds:
            frame = src.read(timeout=1.0)
            if frame is None and src.finished:
                break
            now = time.monotonic()
            if now - last_report >= 1.0:
                last_report = now
                s = src.stats
                lag = (now - frame.timestamp) * 1000 if frame is not None else float("nan")
                print(
                    f"fps={s.measured_fps:5.1f} emitted={s.frames_emitted} read={s.frames_read} "
                    f"dropped={s.frames_dropped} reconnects={s.reconnects} "
                    f"connected={s.connected} frame_age_ms={lag:.0f}"
                )
    s = src.stats
    print(
        f"done: emitted={s.frames_emitted} read={s.frames_read} dropped={s.frames_dropped} "
        f"reconnects={s.reconnects}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
