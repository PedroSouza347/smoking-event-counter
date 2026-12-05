"""Tests for the evaluation protocol formats (labels and splits)."""

from __future__ import annotations

from pathlib import Path

import pytest

from smoking_counter.evaluation import (
    LABEL_COLUMNS,
    LABEL_TYPES,
    LIGHTING_CONDITIONS,
    MATCH_AFTER_S,
    MATCH_BEFORE_S,
    NO_SPLIT,
    SPLITS,
    UNKNOWN_LIGHTING,
    Label,
    LabelError,
    dataset_markdown,
    load_labels,
    load_session_lighting,
    load_splits,
    parse_time,
    protocol_gaps,
    summarize_dataset,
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
    assert load_session_lighting(DOCS / "evaluation" / "splits_template.csv") == {
        "session_12_20261203-201500": "lamp",
        "session_13_20261204-093000": "daylight",
    }


def test_lighting_column_is_optional(tmp_path: Path) -> None:
    old = _write(tmp_path / "old.csv", "session_id,split\ns1,calibration\ns2,test\n")
    assert load_splits(old) == {"s1": "calibration", "s2": "test"}
    assert load_session_lighting(old) == {"s1": UNKNOWN_LIGHTING, "s2": UNKNOWN_LIGHTING}
    new = _write(
        tmp_path / "new.csv", "session_id,split,lighting\ns1,calibration,dim\ns2,test_2,\n"
    )
    assert load_splits(new) == {"s1": "calibration", "s2": "test_2"}
    assert load_session_lighting(new) == {"s1": "dim", "s2": UNKNOWN_LIGHTING}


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
        ("s1,test_3\n", "split must be one of"),
        ("s1,test,sunny\n", "lighting must be empty or one of"),
    ],
)
def test_invalid_splits(tmp_path: Path, rows: str, message: str) -> None:
    path = _write(tmp_path / "splits.csv", "session_id,split,lighting\n" + rows)
    with pytest.raises(LabelError, match=message):
        load_splits(path)


@pytest.mark.parametrize("header", ["session_id,lighting,split", "session_id,split,lighting,x"])
def test_wrong_split_header(tmp_path: Path, header: str) -> None:
    path = _write(tmp_path / "splits.csv", header + "\n")
    with pytest.raises(LabelError, match=r"header must be session_id,split\[,lighting\]"):
        load_splits(path)


# ------------------------------------------------------------- dataset summary


def _labels(session: str, *types: str) -> list[Label]:
    return [Label(session, 10.0 * i, 10.0 * i + 2, t) for i, t in enumerate(types)]


def test_summarize_dataset_counts_per_split() -> None:
    a, b, c = "session_1_20261202-100000", "session_2_20261202-150000", "session_3_20261203-090000"
    labels = (
        _labels(a, "lighting", "lighting", "drink")
        + _labels(b, "lighting", "eat")
        + _labels(c, "phone")
        + _labels("loose", "lighting")
    )
    splits = {a: "calibration", b: "calibration", c: "test_2"}
    lighting = {a: "lamp", b: "daylight", c: UNKNOWN_LIGHTING}
    calib, test2, loose = summarize_dataset(
        labels, splits, lighting, durations={a: 1800, b: 3600, c: 900}
    )
    assert (calib.split, calib.sessions, calib.days) == ("calibration", 2, 1)
    assert calib.hours == pytest.approx(1.5)
    assert calib.labels == {"lighting": 3, "drink": 1, "eat": 1}
    assert (calib.lightings, calib.negatives) == (3, 2)
    assert calib.lighting == {"lamp": 1, "daylight": 1}
    assert (test2.split, test2.days, test2.lighting) == ("test_2", 1, {UNKNOWN_LIGHTING: 1})
    assert (loose.split, loose.sessions, loose.hours) == (NO_SPLIT, 1, None)  # no duration

    gaps = protocol_gaps([calib, test2, loose])
    assert "calibration: 3 lighting labels, needs 6" in gaps
    assert "calibration: 2 negative labels, needs 6" in gaps
    assert "calibration: no phone labels" in gaps
    assert "test_2: no eat labels" in gaps
    assert "1 labeled session(s) are not in the split file" in gaps
    assert not any(g.startswith("test_2") for g in protocol_gaps([test2], closed=["test_2"]))

    md = dataset_markdown([calib, test2])
    assert "| split | sessions | days | hours | lighting | drink | eat | phone |" in md
    assert "| calibration | 2 | 1 | 1.50 | 3 | 1 | 1 | 0 |" in md
    assert "| test_2 | 0 | 0 | 1 |" in md  # daylight, lamp, unknown


def test_complete_split_has_no_gaps() -> None:
    labels = _labels("s", *["lighting"] * 6, "eat", "phone", *["drink"] * 4)
    (summary,) = summarize_dataset(labels, {"s": "test_2"})
    assert summary.hours is None and summary.lighting == {UNKNOWN_LIGHTING: 1}
    assert protocol_gaps([summary]) == []


def test_documentation_matches_the_code() -> None:
    """Section 6 of METHODOLOGY.md documents exactly the formats the code accepts."""
    assert "event_start - 2 s  <=  t  <=  event_end + 5 s" in METHODOLOGY
    assert (MATCH_BEFORE_S, MATCH_AFTER_S) == (2.0, 5.0)
    for label_type in LABEL_TYPES:
        assert f"`{label_type}`" in METHODOLOGY
    for column in LABEL_COLUMNS:
        assert f"`{column}`" in METHODOLOGY
    for value in (*SPLITS, *LIGHTING_CONDITIONS, "lighting"):
        assert f"`{value}`" in METHODOLOGY
