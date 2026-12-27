"""Tests for smoking_counter.storage using temporary databases."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from smoking_counter import __version__
from smoking_counter.config import Config
from smoking_counter.frame_times import load_frame_times
from smoking_counter.storage import (
    SCHEMA_VERSION,
    EventStore,
    FrameRecorder,
    PrivacyError,
    config_hash,
    local_iso,
    utc_iso,
)

T0 = 1_764_712_490.123  # 2025-12-02T21:54:50.123Z


@pytest.fixture
def store(tmp_path: Path):
    with EventStore(tmp_path / "data" / "events.sqlite3") as s:
        yield s


def test_creates_database_in_wal_mode(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "dir" / "events.sqlite3"
    with EventStore(path) as s:
        assert path.exists()
        assert s.schema_version == SCHEMA_VERSION
        assert s.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_reopen_keeps_data_and_does_not_migrate_twice(tmp_path: Path) -> None:
    path = tmp_path / "events.sqlite3"
    with EventStore(path) as s:
        s.insert_event(T0, 0.5, {}, "h")
    with EventStore(path) as s:
        assert len(s.events()) == 1
        assert s.schema_version == SCHEMA_VERSION


def test_newer_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "events.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    conn.close()
    with pytest.raises(RuntimeError, match="newer than this program"):
        EventStore(path).open()


def test_timestamps() -> None:
    assert utc_iso(T0) == "2025-12-02T21:54:50.123Z"
    local = datetime.fromisoformat(local_iso(T0))
    assert local.utcoffset() is not None  # offset is stored
    assert local.timestamp() == pytest.approx(T0, abs=1e-3)


def test_event_round_trip(store: EventStore) -> None:
    features = {"flame_frames": 5, "min_hand_distance": 0.31, "duration_s": 1.2}
    sid = store.start_session("phone", "cfg123", T0)
    eid = store.insert_event(T0 + 10, 0.734, features, "cfg123", sid)
    (e,) = store.events()
    assert e.id == eid and e.session_id == sid
    assert e.ts_utc == utc_iso(T0 + 10)
    assert e.ts_local == local_iso(T0 + 10)
    assert e.confidence == pytest.approx(0.734)
    assert e.features == features
    assert e.config_hash == "cfg123"
    assert e.app_version == __version__


def test_events_time_filter_and_order(store: EventStore) -> None:
    for offset in (30, 10, 20):
        store.insert_event(T0 + offset, 0.5, {"o": offset}, "h")
    assert [e.features["o"] for e in store.events()] == [10, 20, 30]
    filtered = store.events(start_utc=utc_iso(T0 + 15), end_utc=utc_iso(T0 + 30))
    assert [e.features["o"] for e in filtered] == [20]


def test_session_lifecycle(store: EventStore) -> None:
    sid = store.start_session("http://phone:4747/video", "h", T0)
    store.heartbeat(sid, T0 + 30, frames=450)
    (s,) = store.sessions()
    assert s.ended_utc is None and s.duration_s == pytest.approx(30)
    store.end_session(sid, T0 + 3600, frames=54000)
    (s,) = store.sessions()
    assert s.end_reason == "stopped"
    assert s.frames == 54000
    assert s.duration_s == pytest.approx(3600)
    assert s.ended_local == local_iso(T0 + 3600)


def test_interrupted_session_is_closed_at_last_heartbeat(tmp_path: Path) -> None:
    path = tmp_path / "events.sqlite3"
    s = EventStore(path).open()
    sid = s.start_session("phone", "h", T0)
    s.heartbeat(sid, T0 + 60, frames=900)
    s.conn.close()  # process "dies": end_session is never called
    with EventStore(path) as s2:
        (session,) = s2.sessions()
    assert session.end_reason == "interrupted"
    assert session.ended_utc == utc_iso(T0 + 60)
    assert session.duration_s == pytest.approx(60)


_WRITER = """
import sys, time
sys.path.insert(0, sys.argv[2])
from smoking_counter.storage import EventStore
s = EventStore(sys.argv[1]).open()
sid = s.start_session("phone", "h", time.time())
print("ready", flush=True)
i = 0
while True:
    s.insert_event(time.time(), 0.5, {"i": i}, "h", sid)
    s.heartbeat(sid, time.time(), i)
    i += 1
"""


def test_killing_the_process_does_not_corrupt_the_database(tmp_path: Path) -> None:
    path = tmp_path / "events.sqlite3"
    src = Path(__file__).resolve().parents[1] / "src"
    proc = subprocess.Popen(
        [sys.executable, "-c", _WRITER, str(path), str(src)],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None and proc.stdout.readline().strip() == "ready"
    time.sleep(0.5)  # writing as fast as it can
    proc.kill()
    proc.wait()

    with EventStore(path) as s:
        assert s.conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        s.close_interrupted_sessions(stale_after_s=0)  # it just died: not stale yet
        events = s.events()
        (session,) = s.sessions()
    assert len(events) > 0
    assert [e.features["i"] for e in events] == list(range(len(events)))  # no gaps
    assert session.end_reason == "interrupted"


def test_config_hash_is_stable_and_sensitive() -> None:
    a, b = Config(), Config()
    assert config_hash(a) == config_hash(b)
    assert len(config_hash(a)) == 16
    from dataclasses import replace

    changed = replace(a, events=replace(a.events, cooldown_s=45.0))
    assert config_hash(changed) != config_hash(a)


# ------------------------------------------------------------ recordings


@pytest.mark.parametrize(
    ("privacy_mode", "record_frames"), [(True, False), (True, True), (False, False)]
)
def test_recorder_refuses_without_explicit_opt_in(
    tmp_path: Path, privacy_mode: bool, record_frames: bool
) -> None:
    with pytest.raises(PrivacyError):
        FrameRecorder(
            tmp_path / "rec", privacy_mode=privacy_mode, record_frames=record_frames, fps=15
        )
    assert not (tmp_path / "rec").exists()


def test_recorder_writes_video_when_opted_in(tmp_path: Path) -> None:
    import cv2

    rec = FrameRecorder(
        tmp_path / "rec", privacy_mode=False, record_frames=True, fps=15, session_id=7
    )
    assert not (tmp_path / "rec").exists()  # nothing written before the first frame
    for i in range(10):
        rec.write(np.full((48, 64, 3), i * 20, dtype=np.uint8), 100.0 + i * 0.1, T0 + i * 0.1)
    rec.close()
    assert rec.path.name.startswith("session_7_") and rec.path.exists()
    cap = cv2.VideoCapture(str(rec.path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 10
    cap.release()
    times = load_frame_times(rec.path, 10, 15.0)
    assert times is not None
    assert times.times == pytest.approx([i * 0.1 for i in range(10)])


def test_recent_open_session_is_not_closed(tmp_path: Path) -> None:
    """A session another process is still recording must stay open."""
    path = tmp_path / "events.sqlite3"
    writer = EventStore(path).open()
    sid = writer.start_session("phone", "h", time.time())
    with EventStore(path) as other_writer:  # e.g. a second run started by mistake
        assert other_writer.close_interrupted_sessions() == 0
    with EventStore(path, close_stale=False) as reader:
        (session,) = reader.sessions()
        assert session.ended_utc is None
    writer.end_session(sid, time.time(), 10)
    writer.close()


def test_reader_never_closes_sessions(tmp_path: Path) -> None:
    path = tmp_path / "events.sqlite3"
    s = EventStore(path).open()
    s.start_session("phone", "h", T0)  # very old, never ended
    s.conn.close()
    with EventStore(path, close_stale=False) as reader:
        (session,) = reader.sessions()
    assert session.ended_utc is None
    with EventStore(path) as writer:
        (session,) = writer.sessions()
    assert session.end_reason == "interrupted"
