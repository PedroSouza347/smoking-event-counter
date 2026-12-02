"""Evaluation against self-recorded, labeled sessions.

This module defines the ground-truth formats of the evaluation protocol
(``docs/METHODOLOGY.md`` section 6) and loads and validates them:

* **Labels** (``labels.csv``): one row per labeled action in a recording,
  with the columns :data:`LABEL_COLUMNS`. Times are positions in the video,
  ``H:MM:SS``, ``MM:SS`` or seconds, with optional decimals.
* **Splits** (``splits.csv``): which recordings are used for calibration and
  which are held out for the final test, with the columns :data:`SPLIT_COLUMNS`.

The matching of predictions to labels and the ``evaluate`` command are added
in #14.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

LABEL_COLUMNS = ("session_id", "event_start", "event_end", "type", "notes")
SPLIT_COLUMNS = ("session_id", "split")

POSITIVE_TYPE = "lighting"
NEGATIVE_TYPES = (
    "drink",
    "eat",
    "phone",
    "face_touch",
    "yawn_cough",
    "other_hand_to_mouth",
    "other_flame",
)
LABEL_TYPES = (POSITIVE_TYPE, *NEGATIVE_TYPES)
SPLITS = ("calibration", "test")

MATCH_BEFORE_S = 2.0
"""A predicted event may be up to this many seconds before the labeled start."""
MATCH_AFTER_S = 5.0
"""A predicted event may be up to this many seconds after the labeled end."""

_TIME = re.compile(r"^(?:(?:(\d+):)?([0-5]?\d):)?(\d+(?:\.\d+)?)$")


class LabelError(ValueError):
    """A label or split file does not follow the protocol format."""


def parse_time(value: str) -> float:
    """Video position ``H:MM:SS``, ``MM:SS`` or seconds (decimals allowed) -> seconds."""
    m = _TIME.match(value.strip())
    if not m:
        raise ValueError(f"expected H:MM:SS, MM:SS or seconds, got {value!r}")
    hours, minutes, seconds = m.groups()
    if (hours or minutes) and float(seconds) >= 60:
        raise ValueError(f"seconds must be below 60 in {value!r}")
    return int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(seconds)


@dataclass(frozen=True)
class Label:
    session_id: str
    start: float
    """Seconds from the start of the recording."""
    end: float
    type: str
    notes: str = ""

    @property
    def is_positive(self) -> bool:
        return self.type == POSITIVE_TYPE


def _read_rows(path: Path, columns: tuple[str, ...]) -> Iterable[tuple[int, dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = tuple(h.strip() for h in (reader.fieldnames or ()))
        if header != columns:
            raise LabelError(f"{path}: header must be {','.join(columns)}, got {','.join(header)}")
        for line, row in enumerate(reader, start=2):
            if not any((v or "").strip() for v in row.values()):
                continue  # blank line
            yield line, {k.strip(): (v or "").strip() for k, v in row.items() if k}


def load_labels(path: str | Path) -> list[Label]:
    """Read and validate a label file. Raises :class:`LabelError` naming the line."""
    path = Path(path)
    labels: list[Label] = []
    for line, row in _read_rows(path, LABEL_COLUMNS):
        where = f"{path}:{line}"
        if not row["session_id"]:
            raise LabelError(f"{where}: session_id is empty")
        try:
            start, end = parse_time(row["event_start"]), parse_time(row["event_end"])
        except ValueError as exc:
            raise LabelError(f"{where}: {exc}") from None
        if end < start:
            raise LabelError(f"{where}: event_end is before event_start")
        if row["type"] not in LABEL_TYPES:
            raise LabelError(f"{where}: type must be one of {', '.join(LABEL_TYPES)}")
        labels.append(Label(row["session_id"], start, end, row["type"], row["notes"]))
    return sorted(labels, key=lambda lb: (lb.session_id, lb.start))


def load_splits(path: str | Path) -> dict[str, str]:
    """Read and validate a split file: ``{session_id: "calibration" | "test"}``."""
    path = Path(path)
    splits: dict[str, str] = {}
    for line, row in _read_rows(path, SPLIT_COLUMNS):
        where = f"{path}:{line}"
        session, split = row["session_id"], row["split"]
        if not session:
            raise LabelError(f"{where}: session_id is empty")
        if split not in SPLITS:
            raise LabelError(f"{where}: split must be one of {', '.join(SPLITS)}")
        if session in splits:
            raise LabelError(f"{where}: session {session} is listed twice")
        splits[session] = split
    return splits
