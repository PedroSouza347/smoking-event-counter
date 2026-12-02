"""Tests for the evaluation protocol formats (labels and splits)."""

from __future__ import annotations

from pathlib import Path

import pytest

from smoking_counter.evaluation import (
    LABEL_COLUMNS,
    LABEL_TYPES,
    MATCH_AFTER_S,
    MATCH_BEFORE_S,
    LabelError,
    load_labels,
    load_splits,
    parse_time,
)

DOCS = Path(__file__).resolve().parents[1] / "docs"
METHODOLOGY = (DOCS / "METHODOLOGY.md").read_text(encoding="utf-8")


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("0:04:12", 252.0),
        ("1:00:00", 3600.0),
        ("4:12", 252.0),
        ("12:05.5", 725.5),
        ("75", 75.0),
        ("75.25", 75.25),
        (" 0:00:01 ", 1.0),
    ],
)
def test_parse_time(text: str, seconds: float) -> None:
    assert parse_time(text) == pytest.approx(seconds)


@pytest.mark.parametrize("text", ["", "abc", "1:2:3:4", "0:60:00", "1:75", "-5", "4:60"])
def test_parse_time_rejects(text: str) -> None:
    with pytest.raises(ValueError):
        parse_time(text)


def test_label_template_is_valid() -> None:
    labels = load_labels(DOCS / "evaluation" / "labels_template.csv")
    assert len(labels) == 6
    assert sum(lb.is_positive for lb in labels) == 3
    first = labels[0]
    assert first.session_id == "session_12_20261203-201500"
    assert (first.start, first.end) == (252.0, 260.0)
    assert labels == sorted(labels, key=lambda lb: (lb.session_id, lb.start))


def test_split_template_is_valid() -> None:
    splits = load_splits(DOCS / "evaluation" / "splits_template.csv")
    assert splits == {
        "session_12_20261203-201500": "calibration",
        "session_13_20261204-093000": "test",
    }
    labels = load_labels(DOCS / "evaluation" / "labels_template.csv")
    assert {lb.session_id for lb in labels} == set(splits)


def test_bom_and_blank_lines_are_accepted(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    path.write_text(
        "﻿" + ",".join(LABEL_COLUMNS) + "\n\ns1,1:00,1:05,lighting,\n\n", encoding="utf-8"
    )
    (label,) = load_labels(path)
    assert label.type == "lighting" and label.notes == ""


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (",0:10,0:12,lighting,", "session_id is empty"),
        ("s1,ten,0:12,lighting,", "expected H:MM:SS"),
        ("s1,0:12,0:10,lighting,", "event_end is before event_start"),
        ("s1,0:10,0:12,smoking,", "type must be one of"),
    ],
)
def test_invalid_label_rows_name_the_line(tmp_path: Path, row: str, message: str) -> None:
    good = "s1,0:01,0:02,drink,"
    path = _write(tmp_path / "labels.csv", ",".join(LABEL_COLUMNS) + f"\n{good}\n{row}\n")
    with pytest.raises(LabelError, match=message) as info:
        load_labels(path)
    assert "labels.csv:3" in str(info.value)


def test_wrong_label_header(tmp_path: Path) -> None:
    path = _write(tmp_path / "labels.csv", "session,start,end,type,notes\n")
    with pytest.raises(LabelError, match="header must be"):
        load_labels(path)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("s1,training\n", "split must be one of"),
        (",test\n", "session_id is empty"),
        ("s1,test\ns1,calibration\n", "listed twice"),
    ],
)
def test_invalid_splits(tmp_path: Path, rows: str, message: str) -> None:
    path = _write(tmp_path / "splits.csv", "session_id,split\n" + rows)
    with pytest.raises(LabelError, match=message):
        load_splits(path)


def test_documentation_matches_the_code() -> None:
    """Section 6 of METHODOLOGY.md documents exactly the formats the code accepts."""
    assert "event_start - 2 s  <=  t  <=  event_end + 5 s" in METHODOLOGY
    assert (MATCH_BEFORE_S, MATCH_AFTER_S) == (2.0, 5.0)
    for label_type in LABEL_TYPES:
        assert f"`{label_type}`" in METHODOLOGY
    for column in LABEL_COLUMNS:
        assert f"`{column}`" in METHODOLOGY
