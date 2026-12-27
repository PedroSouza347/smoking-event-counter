"""Real capture times of the frames in a recorded video.

A video file has one fixed frame rate, but a phone stream does not: in dim
light or on a weak Wi-Fi link fewer frames arrive, and none during a dropout.
A recording then plays faster than real time and is shorter than the session.
The recorder therefore writes a small CSV file next to each video,
``<video name>.times.csv``, with one row per frame:

* ``time_s``: seconds since the first frame, from a monotonic clock;
* ``local_time``: local clock time with the UTC offset, to find a moment by
  the time of day. Empty when the source is a file, which has no clock time.

Offline runs use ``time_s`` as the frame time, so time windows, the cooldown
and the observed hours are the same as in the live run. Labels and
predictions stay in video positions (frame number / frame rate), which is
what a video player shows; :meth:`FrameTimes.video_position` converts.

Recordings without this file, made before it existed, use the frame rate.
"""

from __future__ import annotations

import csv
import logging
import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Any

logger = logging.getLogger(__name__)

TIMES_SUFFIX = ".times.csv"
COLUMNS = ("time_s", "local_time")


def times_path(video: str | Path) -> Path:
    """The frame times file that belongs to ``video``."""
    return Path(video).with_suffix(TIMES_SUFFIX)


@dataclass(frozen=True)
class FrameTimes:
    """Capture time of every frame of a video, in seconds since the first one."""

    times: tuple[float, ...]
    fps: float
    """Frame rate stored in the video file."""

    @property
    def duration_s(self) -> float:
        """Real time covered by the recording, including the last frame."""
        return self.times[-1] - self.times[0] + 1.0 / self.fps

    def video_position(self, time_s: float) -> float:
        """Position in the video (seconds, as a player shows it) at a real time."""
        return max(0, bisect_right(self.times, time_s) - 1) / self.fps


class FrameTimesWriter:
    """Writes the frame times file while a video is being recorded."""

    def __init__(self, path: Path) -> None:
        self._file: IO[str] = path.open("w", newline="", encoding="utf-8")
        self._writer: Any = csv.writer(self._file, lineterminator="\n")
        self._writer.writerow(COLUMNS)
        self._first: float | None = None

    def write(self, timestamp: float, wall_time: float | None) -> None:
        if self._first is None:
            self._first = timestamp
        local = ""
        if wall_time is not None:
            clock = datetime.fromtimestamp(wall_time).astimezone()
            local = clock.isoformat(timespec="milliseconds")
        self._writer.writerow((f"{timestamp - self._first:.4f}", local))

    def close(self) -> None:
        self._file.close()


def _read(path: Path) -> list[float]:
    with path.open(newline="", encoding="utf-8") as f:
        return [float(row["time_s"]) for row in csv.DictReader(f)]


def _valid(times: Sequence[float]) -> bool:
    # Equal times are normal: the monotonic clock of Python 3.12 on Windows
    # advances in steps of about 16 ms, and two frames can arrive in one step.
    return all(math.isfinite(t) for t in times) and all(
        a <= b for a, b in zip(times, times[1:], strict=False)
    )


def load_frame_times(video: str | Path, frames: int, fps: float) -> FrameTimes | None:
    """Frame times of ``video``, or None when there are none.

    A file that does not fit the video (different number of frames, times that
    go backwards, unreadable) is reported and ignored, because wrong times
    are worse than the frame rate.
    """
    path = times_path(video)
    if not path.is_file():
        return None
    try:
        times = _read(path)
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
        logger.warning("%s: cannot read frame times (%r); using the frame rate", path.name, exc)
        return None
    if not times or len(times) != frames:
        logger.warning(
            "%s: %d times for %d frames; using the frame rate", path.name, len(times), frames
        )
        return None
    if not _valid(times):
        logger.warning("%s: times go backwards; using the frame rate", path.name)
        return None
    return FrameTimes(tuple(times), fps)
