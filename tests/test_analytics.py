"""Tests for smoking_counter.analytics with a fixture database of known events."""

from __future__ import annotations

import csv
import math
from datetime import date, datetime
from pathlib import Path

import pytest

from smoking_counter import analytics
from smoking_counter.storage import EventStore


def wall(text: str) -> float:
    """Local wall-clock time 'YYYY-MM-DD HH:MM' -> epoch seconds (any time zone)."""
    return datetime.fromisoformat(text).timestamp()


# (session start, session end, [event times]); all local time.
FIXTURE = [
    (
        "2026-03-02 08:00",
        "2026-03-02 12:00",
        ["2026-03-02 08:15", "2026-03-02 09:40", "2026-03-02 11:59"],
    ),
    ("2026-03-03 20:30", "2026-03-03 23:30", ["2026-03-03 21:00", "2026-03-03 21:30"]),
    ("2026-03-04 10:00", "2026-03-04 11:00", []),  # observed, no events
    # 2026-03-05: no session at all
    ("2026-03-06 23:00", "2026-03-07 01:00", ["2026-03-07 00:30"]),  # crosses midnight
]


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "data" / "events.sqlite3"
    with EventStore(path) as store:
        for start, end, events in FIXTURE:
            sid = store.start_session("phone", "h", wall(start))
            for t in events:
                store.insert_event(wall(t), 0.7, {"flame_frames": 3}, "h", sid)
            store.end_session(sid, wall(end), frames=0)
    return path


@pytest.fixture
def frames(db: Path):
    return analytics.load(db)


def _col(table, name):
    return [None if isinstance(v, float) and math.isnan(v) else v for v in table[name]]


def test_daily_counts(frames) -> None:
    table, summary = analytics.aggregate(*frames, by="day")
    assert list(table.columns) == ["date", "events", "observed_hours", "events_per_hour"]
    assert list(table["date"]) == [
        "2026-03-02",
        "2026-03-03",
        "2026-03-04",
        "2026-03-05",
        "2026-03-06",
        "2026-03-07",
    ]
    assert list(table["events"]) == [3, 2, 0, 0, 0, 1]
    assert list(table["observed_hours"]) == [4.0, 3.0, 1.0, 0.0, 1.0, 1.0]
    assert _col(table, "events_per_hour") == [0.75, 0.667, 0.0, None, 0.0, 1.0]
    assert summary.events == 6
    assert summary.observed_hours == pytest.approx(10.0)
    assert summary.days == 6
    assert summary.events_per_hour == pytest.approx(0.6)


def test_day_with_session_but_no_events_is_zero(frames) -> None:
    table, _ = analytics.aggregate(*frames, by="day")
    row = table[table["date"] == "2026-03-04"].iloc[0]
    assert row["events"] == 0 and row["observed_hours"] == 1.0 and row["events_per_hour"] == 0


def test_hourly_counts(frames) -> None:
    table, summary = analytics.aggregate(*frames, by="hour")
    assert list(table["hour"]) == list(range(24))
    events = dict(zip(table["hour"], table["events"], strict=True))
    assert {h: n for h, n in events.items() if n} == {0: 1, 8: 1, 9: 1, 11: 1, 21: 2}
    hours = dict(zip(table["hour"], table["observed_hours"], strict=True))
    expected = {0: 1.0, 8: 1.0, 9: 1.0, 10: 2.0, 11: 1.0, 20: 0.5, 21: 1.0, 22: 1.0, 23: 1.5}
    assert {h: v for h, v in hours.items() if v} == expected
    rate = dict(zip(table["hour"], _col(table, "events_per_hour"), strict=True))
    assert rate[21] == 2.0 and rate[10] == 0.0 and rate[3] is None
    assert summary.events == 6


def test_date_filter_is_inclusive(frames) -> None:
    table, summary = analytics.aggregate(
        *frames, by="day", start=date(2026, 3, 3), end=date(2026, 3, 4)
    )
    assert list(table["date"]) == ["2026-03-03", "2026-03-04"]
    assert list(table["events"]) == [2, 0]
    assert summary.observed_hours == pytest.approx(4.0)


def test_session_crossing_the_range_end_is_clipped(frames) -> None:
    table, summary = analytics.aggregate(
        *frames, by="day", start=date(2026, 3, 6), end=date(2026, 3, 6)
    )
    assert list(table["observed_hours"]) == [1.0]  # 23:00-24:00 only
    assert list(table["events"]) == [0]  # the 00:30 event is on the next day
    assert summary.days == 1


def test_empty_database(tmp_path: Path) -> None:
    path = tmp_path / "empty.sqlite3"
    EventStore(path).open().close()
    table, summary = analytics.aggregate(*analytics.load(path), by="day")
    assert table.empty and summary.events == 0 and summary.events_per_hour is None


def test_empty_range_with_explicit_dates_has_zero_rows(tmp_path: Path) -> None:
    path = tmp_path / "empty.sqlite3"
    EventStore(path).open().close()
    table, _ = analytics.aggregate(
        *analytics.load(path), by="day", start=date(2026, 1, 1), end=date(2026, 1, 3)
    )
    assert list(table["events"]) == [0, 0, 0]
    assert list(table["observed_hours"]) == [0.0, 0.0, 0.0]


def test_invalid_grouping(frames) -> None:
    with pytest.raises(ValueError):
        analytics.aggregate(*frames, by="week")


def test_export_csv(frames, tmp_path: Path) -> None:
    table, _ = analytics.aggregate(*frames, by="day")
    path = analytics.export_csv(table, tmp_path / "out" / "daily.csv")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == analytics.CSV_COLUMNS["day"]
    assert len(rows) == 6  # one row per period
    assert rows[0] == {
        "date": "2026-03-02",
        "events": "3",
        "observed_hours": "4.000",
        "events_per_hour": "0.750",
    }
    assert rows[3]["events_per_hour"] == ""  # nothing observed that day


@pytest.mark.parametrize("by", ["day", "hour"])
def test_chart_is_rendered_without_a_window(frames, tmp_path: Path, by: str) -> None:
    import matplotlib

    table, _ = analytics.aggregate(*frames, by=by)
    path = analytics.render_chart(table, by, tmp_path / "charts" / f"{by}.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert matplotlib.get_backend().lower() == "agg"
