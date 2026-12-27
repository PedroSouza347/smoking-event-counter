"""Event persistence.

Stores event records (timestamp, confidence score, feature values) and
observation sessions in SQLite. By default no video or image data is ever
written: frames are only recorded by :class:`FrameRecorder`, which refuses to
start unless ``privacy.privacy_mode`` is false **and**
``privacy.record_frames`` is true.

Database
--------
* Standard library ``sqlite3`` in WAL mode. Every write is its own
  transaction, so killing the process loses at most the write in progress
  and never corrupts the file.
* Timestamps are stored twice: UTC ISO 8601 (``...Z``) for ordering and
  local ISO 8601 with the UTC offset (``...-03:00``) for grouping by day/hour.
* The schema version is kept in ``PRAGMA user_version``; :data:`MIGRATIONS`
  are applied in order when a database is opened.

Sessions
--------
A session is one ``smoking-counter run``. Its start, end and a periodic
heartbeat are stored, so the number of observed hours is known even when no
event happens. A session whose process was killed has no end time. When a
writer opens the store (``close_stale=True``, the default), open sessions
without a heartbeat for ``STALE_AFTER_S`` are closed at their last heartbeat
with ``end_reason = 'interrupted'``. Readers (``close_stale=False``) change
nothing, so reading while ``run`` is recording does not end its session.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from smoking_counter import __version__
from smoking_counter.frame_times import FrameTimesWriter, times_path

if TYPE_CHECKING:
    import numpy as np

MIGRATIONS: tuple[str, ...] = (
    # 1: sessions and events
    """
    CREATE TABLE sessions (
        id INTEGER PRIMARY KEY,
        started_utc TEXT NOT NULL,
        started_local TEXT NOT NULL,
        last_seen_utc TEXT NOT NULL,
        ended_utc TEXT,
        ended_local TEXT,
        end_reason TEXT,
        source TEXT NOT NULL,
        frames INTEGER NOT NULL DEFAULT 0,
        config_hash TEXT NOT NULL,
        app_version TEXT NOT NULL
    );
    CREATE TABLE events (
        id INTEGER PRIMARY KEY,
        session_id INTEGER REFERENCES sessions(id),
        ts_utc TEXT NOT NULL,
        ts_local TEXT NOT NULL,
        confidence REAL NOT NULL,
        features_json TEXT NOT NULL,
        config_hash TEXT NOT NULL,
        app_version TEXT NOT NULL
    );
    CREATE INDEX events_ts_utc ON events(ts_utc);
    CREATE INDEX sessions_started_utc ON sessions(started_utc);
    """,
)
SCHEMA_VERSION = len(MIGRATIONS)

STALE_AFTER_S = 120.0
"""An open session without a heartbeat for this long belongs to a dead process.
Must be well above ``storage.heartbeat_s``."""


def utc_iso(wall_time: float) -> str:
    """UTC ISO 8601 with millisecond precision, e.g. ``2026-12-02T21:54:50.123Z``."""
    dt = datetime.fromtimestamp(wall_time, tz=UTC)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def local_iso(wall_time: float) -> str:
    """Local ISO 8601 with UTC offset, e.g. ``2026-12-02T18:54:50.123-03:00``."""
    return datetime.fromtimestamp(wall_time).astimezone().isoformat(timespec="milliseconds")


def config_hash(config: Any) -> str:
    """Short, stable hash of a configuration dataclass (16 hex characters)."""
    data = dataclasses.asdict(config) if dataclasses.is_dataclass(config) else config
    canonical = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class StoredEvent:
    id: int
    session_id: int | None
    ts_utc: str
    ts_local: str
    confidence: float
    features: dict[str, Any]
    config_hash: str
    app_version: str


@dataclass(frozen=True)
class StoredSession:
    id: int
    started_utc: str
    started_local: str
    last_seen_utc: str
    ended_utc: str | None
    ended_local: str | None
    end_reason: str | None
    source: str
    frames: int
    config_hash: str
    app_version: str

    @property
    def duration_s(self) -> float:
        """Observed seconds: until the end, or the last heartbeat if still open."""
        end = self.ended_utc or self.last_seen_utc
        return (_parse_utc(end) - _parse_utc(self.started_utc)).total_seconds()


def _parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class EventStore:
    """SQLite store for sessions and lighting events.

    Use as a context manager, or call :meth:`open` and :meth:`close`.
    The parent directory of ``path`` is created if needed.
    """

    def __init__(self, path: str | Path, close_stale: bool = True) -> None:
        self.path = Path(path)
        self.close_stale = close_stale
        self._conn: sqlite3.Connection | None = None

    # ------------------------------------------------------------ lifecycle

    def open(self) -> EventStore:
        if self._conn is not None:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: autocommit, explicit transactions in _migrate.
        conn = sqlite3.connect(self.path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        self._conn = conn
        self._migrate()
        if self.close_stale:
            self.close_interrupted_sessions()
        return self

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> EventStore:
        return self.open()

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("EventStore is not open")
        return self._conn

    @property
    def schema_version(self) -> int:
        return int(self.conn.execute("PRAGMA user_version").fetchone()[0])

    def _migrate(self) -> None:
        current = self.schema_version
        if current > SCHEMA_VERSION:
            raise RuntimeError(
                f"{self.path} has schema version {current}, newer than this program "
                f"({SCHEMA_VERSION}); update smoking-counter"
            )
        for version in range(current + 1, SCHEMA_VERSION + 1):
            script = MIGRATIONS[version - 1]
            self.conn.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {version};\nCOMMIT;")

    # ------------------------------------------------------------- sessions

    def start_session(self, source: str, cfg_hash: str, wall_time: float) -> int:
        cur = self.conn.execute(
            "INSERT INTO sessions (started_utc, started_local, last_seen_utc, source, "
            "config_hash, app_version) VALUES (?, ?, ?, ?, ?, ?)",
            (
                utc_iso(wall_time),
                local_iso(wall_time),
                utc_iso(wall_time),
                source,
                cfg_hash,
                __version__,
            ),
        )
        return int(cur.lastrowid)

    def heartbeat(self, session_id: int, wall_time: float, frames: int) -> None:
        """Record that the session is still observing (call every few seconds)."""
        self.conn.execute(
            "UPDATE sessions SET last_seen_utc = ?, frames = ? WHERE id = ?",
            (utc_iso(wall_time), frames, session_id),
        )

    def end_session(
        self, session_id: int, wall_time: float, frames: int, reason: str = "stopped"
    ) -> None:
        self.conn.execute(
            "UPDATE sessions SET last_seen_utc = ?, ended_utc = ?, ended_local = ?, "
            "frames = ?, end_reason = ? WHERE id = ?",
            (
                utc_iso(wall_time),
                utc_iso(wall_time),
                local_iso(wall_time),
                frames,
                reason,
                session_id,
            ),
        )

    def close_interrupted_sessions(
        self, stale_after_s: float = STALE_AFTER_S, now: float | None = None
    ) -> int:
        """End sessions left open by a killed process at their last heartbeat.

        Only sessions whose last heartbeat is older than ``stale_after_s`` are
        closed, so a session that another process is still recording is kept.
        """
        cutoff = utc_iso((time.time() if now is None else now) - stale_after_s)
        rows = self.conn.execute(
            "SELECT id, last_seen_utc FROM sessions WHERE ended_utc IS NULL AND last_seen_utc < ?",
            (cutoff,),
        ).fetchall()
        for row in rows:
            wall = _parse_utc(row["last_seen_utc"]).timestamp()
            self.conn.execute(
                "UPDATE sessions SET ended_utc = ?, ended_local = ?, end_reason = 'interrupted' "
                "WHERE id = ?",
                (row["last_seen_utc"], local_iso(wall), row["id"]),
            )
        return len(rows)

    def sessions(self) -> list[StoredSession]:
        rows = self.conn.execute("SELECT * FROM sessions ORDER BY started_utc, id").fetchall()
        return [StoredSession(**dict(r)) for r in rows]

    # --------------------------------------------------------------- events

    def insert_event(
        self,
        wall_time: float,
        confidence: float,
        features: Mapping[str, Any],
        cfg_hash: str,
        session_id: int | None = None,
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO events (session_id, ts_utc, ts_local, confidence, features_json, "
            "config_hash, app_version) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                utc_iso(wall_time),
                local_iso(wall_time),
                float(confidence),
                json.dumps(dict(features), sort_keys=True),
                cfg_hash,
                __version__,
            ),
        )
        return int(cur.lastrowid)

    def events(self, start_utc: str | None = None, end_utc: str | None = None) -> list[StoredEvent]:
        """Events ordered by time, optionally with ``start_utc <= ts_utc < end_utc``."""
        query, params = "SELECT * FROM events WHERE 1=1", []
        if start_utc is not None:
            query += " AND ts_utc >= ?"
            params.append(start_utc)
        if end_utc is not None:
            query += " AND ts_utc < ?"
            params.append(end_utc)
        rows = self.conn.execute(query + " ORDER BY ts_utc, id", params).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["features"] = json.loads(d.pop("features_json"))
            result.append(StoredEvent(**d))
        return result


# ------------------------------------------------------------ recordings


class PrivacyError(RuntimeError):
    """Raised when frame recording is requested while privacy mode forbids it."""


class FrameRecorder:
    """Opt-in recording of raw frames to a video file, for building an
    evaluation dataset (#13).

    Refuses to start unless ``privacy_mode`` is false and ``record_frames``
    is true. Writes ``<directory>/session_<id>_<local time>.mp4`` and, next to
    it, the real capture time of every frame (:mod:`smoking_counter.frame_times`),
    because the video itself has a fixed frame rate and the stream does not.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        privacy_mode: bool,
        record_frames: bool,
        fps: float,
        session_id: int | None = None,
        wall_time: float | None = None,
    ) -> None:
        if privacy_mode or not record_frames:
            raise PrivacyError(
                "frame recording needs privacy.privacy_mode: false and privacy.record_frames: true"
            )
        self.directory = Path(directory)
        self.fps = fps
        stamp = datetime.fromtimestamp(wall_time or time.time()).strftime("%Y%m%d-%H%M%S")
        name = f"session_{session_id}_{stamp}.mp4" if session_id else f"session_{stamp}.mp4"
        self.path = self.directory / name
        self._writer: Any = None
        self._times: FrameTimesWriter | None = None
        self.frames = 0

    def write(self, image: np.ndarray, timestamp: float, wall_time: float | None) -> None:
        """Add a frame with its capture time (monotonic clock, and wall clock if known)."""
        import cv2

        if self._writer is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            h, w = image.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (w, h))
            if not self._writer.isOpened():
                raise OSError(f"cannot open {self.path} for writing")
            self._times = FrameTimesWriter(times_path(self.path))
        self._writer.write(image)
        if self._times is not None:
            self._times.write(timestamp, wall_time)
        self.frames += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._times is not None:
            self._times.close()
            self._times = None
