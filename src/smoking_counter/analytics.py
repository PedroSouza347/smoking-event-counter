"""Event analytics.

Aggregates stored events into daily and hourly counts, exports CSV files and
renders matplotlib charts.

All grouping uses **local time** as it was recorded (the wall clock of the
computer at the time of the event), so "8 pm" means 8 pm on the day it
happened, even across daylight-saving changes.

Counts are only meaningful together with how long the camera was observing,
so every table also has the observed hours (from the sessions table) and the
rate ``events_per_hour = events / observed_hours``:

* ``--by day``: one row per calendar day in the range, **including days with
  zero events** (and days without any session, with ``observed_hours = 0``).
* ``--by hour``: one row per hour of the day (0 to 23), summed over all days
  in the range.

Charts contain only aggregated numbers, never images of people. They are
rendered with the non-interactive Agg backend, so no window opens.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from smoking_counter.storage import EventStore, StoredEvent, StoredSession

GROUPINGS = ("day", "hour")
CSV_COLUMNS = {
    "day": ["date", "events", "observed_hours", "events_per_hour"],
    "hour": ["hour", "events", "observed_hours", "events_per_hour"],
}


def _to_local_naive(value: str) -> datetime:
    """Local ISO 8601 with offset (or UTC ``...Z``) -> naive local wall-clock time."""
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.endswith("Z"):
        dt = dt.astimezone()  # UTC -> this computer's local time
    return dt.replace(tzinfo=None)


def events_frame(events: Iterable[StoredEvent]) -> pd.DataFrame:
    """One row per event: ``time`` (local, naive), ``confidence``, ``session_id``."""
    rows = [
        {
            "time": _to_local_naive(e.ts_local),
            "confidence": e.confidence,
            "session_id": e.session_id,
        }
        for e in events
    ]
    df = pd.DataFrame(rows, columns=["time", "confidence", "session_id"])
    df["time"] = pd.to_datetime(df["time"])
    return df.sort_values("time", ignore_index=True)


def sessions_frame(sessions: Iterable[StoredSession]) -> pd.DataFrame:
    """One row per session: ``start`` and ``end`` (local, naive)."""
    rows = []
    for s in sessions:
        end = s.ended_local or s.last_seen_utc  # still running: up to the last heartbeat
        rows.append({"start": _to_local_naive(s.started_local), "end": _to_local_naive(end)})
    df = pd.DataFrame(rows, columns=["start", "end"])
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    return df


def load(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ``(events, sessions)`` DataFrames from the SQLite database."""
    with EventStore(path, close_stale=False) as store:
        return events_frame(store.events()), sessions_frame(store.sessions())


def _hour_slices(start: datetime, end: datetime) -> Iterator[tuple[datetime, float]]:
    """Split ``[start, end)`` at clock-hour boundaries: ``(hour start, seconds)``."""
    cursor = start
    while cursor < end:
        boundary = cursor.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        stop = min(boundary, end)
        yield cursor.replace(minute=0, second=0, microsecond=0), (stop - cursor).total_seconds()
        cursor = stop


def observed_hours(sessions: pd.DataFrame, start: date | None, end: date | None) -> pd.Series:
    """Observed hours per clock hour (index: hour start), clipped to ``[start, end]`` days."""
    lo = datetime.combine(start, time.min) if start else None
    hi = datetime.combine(end + timedelta(days=1), time.min) if end else None
    totals: dict[datetime, float] = {}
    for s, e in zip(sessions["start"], sessions["end"], strict=True):
        s, e = s.to_pydatetime(), e.to_pydatetime()
        if lo:
            s = max(s, lo)
        if hi:
            e = min(e, hi)
        for hour, seconds in _hour_slices(s, e):
            totals[hour] = totals.get(hour, 0.0) + seconds / 3600
    return pd.Series(totals, dtype=float).sort_index()


@dataclass(frozen=True)
class Summary:
    events: int
    observed_hours: float
    days: int

    @property
    def events_per_hour(self) -> float | None:
        return self.events / self.observed_hours if self.observed_hours > 0 else None

    @property
    def events_per_day(self) -> float | None:
        return self.events / self.days if self.days else None


def _date_range(
    events: pd.DataFrame, sessions: pd.DataFrame, start: date | None, end: date | None
) -> tuple[date, date] | None:
    """The days covered: the given bounds, else from the first to the last data point."""
    stamps = list(events["time"]) + list(sessions["start"]) + list(sessions["end"])
    if not stamps and (start is None or end is None):
        return None
    first = start or min(stamps).date()
    last = end or max(stamps).date()
    return (first, last) if first <= last else None


def _in_range(events: pd.DataFrame, first: date, last: date) -> pd.DataFrame:
    days = events["time"].dt.date
    return events[(days >= first) & (days <= last)]


def aggregate(
    events: pd.DataFrame,
    sessions: pd.DataFrame,
    by: str = "day",
    start: date | None = None,
    end: date | None = None,
) -> tuple[pd.DataFrame, Summary]:
    """Counts per day or per hour of day, with observed hours and the rate.

    Args:
        events: From :func:`events_frame`.
        sessions: From :func:`sessions_frame`.
        by: ``"day"`` or ``"hour"``.
        start: First local day to include (inclusive), or None for the first data.
        end: Last local day to include (inclusive), or None for the last data.

    Returns:
        The table (columns in :data:`CSV_COLUMNS`) and a :class:`Summary`.
    """
    if by not in GROUPINGS:
        raise ValueError(f"by must be one of {GROUPINGS}, not {by!r}")
    columns = CSV_COLUMNS[by]
    span = _date_range(events, sessions, start, end)
    if span is None:
        return pd.DataFrame(columns=columns), Summary(0, 0.0, 0)
    first, last = span
    ev = _in_range(events, first, last)
    obs = observed_hours(sessions, first, last)

    if by == "day":
        index = pd.Index([d.date() for d in pd.date_range(first, last, freq="D")], name="date")
        counts = ev["time"].dt.date.value_counts()
        hours = (
            obs.groupby([h.date() for h in obs.index]).sum() if len(obs) else pd.Series(dtype=float)
        )
    else:
        index = pd.Index(range(24), name="hour")
        counts = ev["time"].dt.hour.value_counts()
        hours = (
            obs.groupby([h.hour for h in obs.index]).sum() if len(obs) else pd.Series(dtype=float)
        )

    table = pd.DataFrame(index=index)
    table["events"] = counts.reindex(index, fill_value=0).astype(int)
    exact_hours = hours.reindex(index, fill_value=0.0).astype(float)
    rate = table["events"] / exact_hours.where(exact_hours > 0)  # rate before rounding
    table["observed_hours"] = exact_hours.round(3)
    table["events_per_hour"] = rate.round(3)
    table = table.reset_index()
    if by == "day":
        table["date"] = table["date"].map(lambda d: d.isoformat())
    summary = Summary(
        events=int(table["events"].sum()),
        observed_hours=float(obs.sum()) if len(obs) else 0.0,
        days=(last - first).days + 1,
    )
    return table[columns], summary


def export_csv(table: pd.DataFrame, path: str | Path) -> Path:
    """Write the table as CSV (empty rate cells when nothing was observed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.3f")
    return path


def render_chart(table: pd.DataFrame, by: str, path: str | Path, title: str = "") -> Path:
    """Bar chart of events per period, with the events-per-observed-hour rate as a line."""
    import matplotlib

    matplotlib.use("Agg")  # never open a window
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x_col = "date" if by == "day" else "hour"
    x = list(range(len(table)))
    labels = [str(v) for v in table[x_col]]

    fig, ax = plt.subplots(figsize=(max(6.0, 0.35 * len(table) + 2), 4), dpi=100)
    ax.bar(x, table["events"], color="#4C78A8", label="events")
    ax.set_ylabel("events")
    ax.set_xlabel("date" if by == "day" else "hour of day")
    step = max(1, len(labels) // 15)
    if by == "day":
        ax.set_xticks(x[::step], labels[::step], rotation=45, ha="right")
    else:
        ax.set_xticks(x, labels)
    ax.yaxis.get_major_locator().set_params(integer=True)

    rate_ax = ax.twinx()
    rate_ax.plot(x, table["events_per_hour"], color="#F58518", marker="o", label="per hour")
    rate_ax.set_ylabel("events per observed hour")
    rate_ax.set_ylim(bottom=0)

    ax.set_title(
        title or ("Lighting events per day" if by == "day" else "Lighting events per hour of day")
    )
    handles = ax.get_legend_handles_labels()[0] + rate_ax.get_legend_handles_labels()[0]
    ax.legend(handles, ["events", "events per observed hour"], loc="best", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
