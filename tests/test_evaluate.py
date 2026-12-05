"""Tests for matching, metrics, reports and the ``evaluate`` command.

Metric values are computed by hand from small synthetic fixtures. The offline
run uses a synthetic video and a fake landmark detector, so no camera, model
file or network is needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import FPS, FakeDetector, write_video
from smoking_counter import cli
from smoking_counter.cli import EXIT_OK, EXIT_USAGE, main
from smoking_counter.config import load_config
from smoking_counter.evaluation import (
    DUPLICATE,
    UNLABELED,
    Label,
    LabelError,
    Metrics,
    Prediction,
    evaluate_predictions,
    find_recordings,
    match_session,
    run_recording,
)


def _lighting(session: str, start: float, end: float) -> Label:
    return Label(session, start, end, "lighting")


def _p(session: str, t: float) -> Prediction:
    return Prediction(session, t, 0.9)


# ------------------------------------------------------------------- matching


def test_prediction_inside_the_tolerance_matches() -> None:
    label = _lighting("s", 100, 110)
    for t in (98.0, 100.0, 110.0, 115.0):  # start - 2 s ... end + 5 s, inclusive
        assert len(match_session([_p("s", t)], [label]).matched) == 1
    for t in (97.9, 115.1):
        m = match_session([_p("s", t)], [label])
        assert not m.matched and len(m.false_positives) == 1 and m.missed == (label,)


def test_two_predictions_for_one_label_are_one_tp_and_one_fp() -> None:
    m = match_session([_p("s", 101), _p("s", 104)], [_lighting("s", 100, 110)])
    assert len(m.matched) == 1 and m.matched[0][1].time == 101
    assert [p.time for p in m.false_positives] == [104]
    assert m.fp_by_type == {DUPLICATE: 1}
    metrics = Metrics.from_match(m, 3600)
    assert (metrics.tp, metrics.fp, metrics.fn) == (1, 1, 0)


def test_one_prediction_cannot_match_two_labels() -> None:
    labels = [_lighting("s", 100, 101), _lighting("s", 102, 103)]  # overlapping windows
    m = match_session([_p("s", 102)], labels)
    assert len(m.matched) == 1 and len(m.missed) == 1 and not m.false_positives


def test_matching_finds_the_largest_number_of_pairs() -> None:
    # A long label (window 0..35) and a short one (window 8..15). Giving the
    # prediction at 9 s to the long label would leave the short one unmatched.
    long_label = _lighting("s", 2, 30)
    short_label = _lighting("s", 10, 10)
    m = match_session([_p("s", 9), _p("s", 20)], [long_label, short_label])
    assert len(m.matched) == 2 and not m.missed and not m.false_positives
    assert dict((lb.start, p.time) for lb, p in m.matched) == {2: 20, 10: 9}


def test_false_positives_are_counted_per_negative_type() -> None:
    labels = [
        Label("s", 50, 55, "drink"),
        Label("s", 200, 203, "phone"),
        Label("s", 300, 301, "drink"),
    ]
    preds = [_p("s", t) for t in (52, 57, 201, 300, 1000)]
    m = match_session(preds, labels)
    assert m.fp_by_type == {"drink": 3, "phone": 1, UNLABELED: 1}
    assert not m.matched and not m.missed


def test_no_predictions_and_no_labels() -> None:
    m = match_session([], [])
    assert not m.matched and not m.false_positives and not m.missed


# -------------------------------------------------------------------- metrics


@pytest.fixture
def two_sessions():
    """Session a (30 min): 3 lighting, 1 drink; session b (30 min): no labels.

    a: 99 -> TP (label 100-110), 112 -> duplicate FP, 303 -> FP in drink,
       507 -> TP (label 500-505), label 1000-1002 -> FN.
    b: 50 -> FP, unlabeled.
    """
    labels = [
        _lighting("a", 100, 110),
        _lighting("a", 500, 505),
        _lighting("a", 1000, 1002),
        Label("a", 300, 305, "drink"),
    ]
    preds = [_p("a", t) for t in (99, 112, 303, 507)] + [_p("b", 50)]
    return preds, labels, {"a": 1800.0, "b": 1800.0}


def test_metrics_match_hand_computed_values(two_sessions) -> None:
    report = evaluate_predictions(*two_sessions)
    a, b = report.sessions
    assert (a.metrics.tp, a.metrics.fp, a.metrics.fn) == (2, 2, 1)
    assert a.metrics.precision == pytest.approx(0.5)
    assert a.metrics.recall == pytest.approx(2 / 3)
    assert a.metrics.f1 == pytest.approx(4 / 7)  # 2*2 / (2*2 + 2 + 1)
    assert a.metrics.fp_per_hour == pytest.approx(4.0)  # 2 FP in 0.5 h
    assert a.metrics.fp_by_type == {DUPLICATE: 1, "drink": 1}

    assert (b.metrics.tp, b.metrics.fp, b.metrics.fn) == (0, 1, 0)
    assert b.metrics.precision == 0 and b.metrics.recall is None and b.metrics.f1 == 0
    assert b.metrics.fp_per_hour == pytest.approx(2.0)

    total = report.total
    assert (total.tp, total.fp, total.fn) == (2, 3, 1)
    assert total.observed_hours == pytest.approx(1.0)
    assert total.precision == pytest.approx(0.4)
    assert total.recall == pytest.approx(2 / 3)
    assert total.f1 == pytest.approx(0.5)  # 4 / (4 + 3 + 1)
    assert total.fp_per_hour == pytest.approx(3.0)
    assert total.fp_by_type == {DUPLICATE: 1, "drink": 1, UNLABELED: 1}


def test_fp_per_hour_uses_recorded_time_not_event_span() -> None:
    # Two FPs one minute apart in a 2 h recording: 1 FP/h, not 120 FP/h.
    report = evaluate_predictions([_p("s", 600), _p("s", 660)], [], {"s": 7200.0})
    assert report.total.fp_per_hour == pytest.approx(1.0)


def test_session_without_events_still_counts_its_time() -> None:
    report = evaluate_predictions([_p("a", 10)], [], {"a": 1800.0, "quiet": 5400.0})
    assert report.total.fp_per_hour == pytest.approx(0.5)


def test_empty_metrics_are_undefined_not_zero() -> None:
    m = Metrics()
    assert m.precision is None and m.recall is None and m.f1 is None and m.fp_per_hour is None


def test_unknown_sessions_are_rejected() -> None:
    with pytest.raises(ValueError, match="no recording"):
        evaluate_predictions([], [_lighting("x", 1, 2)], {"a": 10.0})
    with pytest.raises(ValueError, match="unknown session"):
        evaluate_predictions([_p("x", 1)], [], {"a": 10.0})


def test_report_json_and_markdown(two_sessions, tmp_path: Path) -> None:
    preds, labels, durations = two_sessions
    report = evaluate_predictions(
        preds, labels, durations, {"a": "calibration", "b": "test"}, "all", "abc123", ["a note"]
    )
    json_path, md_path = report.write(tmp_path / "out", "run")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["total"] == {
        "tp": 2,
        "fp": 3,
        "fn": 1,
        "observed_hours": 1.0,
        "precision": 0.4,
        "recall": 0.6667,
        "f1": 0.5,
        "fp_per_hour": 3.0,
        "fp_by_type": {"drink": 1, DUPLICATE: 1, UNLABELED: 1},
    }
    assert data["config_hash"] == "abc123" and data["notes"] == ["a note"]
    assert data["match_window_s"] == {"before_start": 2.0, "after_end": 5.0}
    assert set(data["split_totals"]) == {"calibration", "test"}
    assert [s["session_id"] for s in data["sessions"]] == ["a", "b"]

    md = md_path.read_text(encoding="utf-8")
    assert "| a | calibration | 0.50 | 2 | 2 | 1 | 0.50 | 0.67 | 0.57 | 4.00 |" in md
    assert "| b | test | 0.50 | 0 | 1 | 0 | 0.00 | - | 0.00 | 2.00 |" in md
    assert "| **total** | all | 1.00 | 2 | 3 | 1 | 0.40 | 0.67 | 0.50 | 3.00 |" in md
    assert "| drink | 1 |" in md and "note: a note" in md


# ------------------------------------------------------------ offline running


@pytest.fixture
def fast_config(tmp_path: Path):
    path = tmp_path / "eval.yaml"
    path.write_text("events:\n  cooldown_s: 5\n", encoding="utf-8")
    return path


def test_run_recording_finds_events_at_video_times(tmp_path: Path, fast_config: Path) -> None:
    video = write_video(tmp_path / "session_1_x.avi", 20.0, [(5.0, 7.0), (14.0, 16.0)])
    FakeDetector.instances.clear()
    result = run_recording(video, load_config(fast_config), FakeDetector)
    assert result.session_id == "session_1_x"
    assert result.duration_s == pytest.approx(20.0)
    assert result.frames == 300
    times = [p.time for p in result.predictions]
    assert len(times) == 2
    # Confirmed on the third flame frame of each run.
    assert times[0] == pytest.approx(5.0 + 2 / FPS, abs=0.2)
    assert times[1] == pytest.approx(14.0 + 2 / FPS, abs=0.2)
    (detector,) = FakeDetector.instances
    assert detector.closed
    assert detector.timestamps[0] == 0.0  # video time, not wall-clock time


def test_find_recordings(tmp_path: Path) -> None:
    (tmp_path / "s1.mp4").write_bytes(b"")
    (tmp_path / "s2.AVI").write_bytes(b"")
    (tmp_path / "labels.csv").write_text("", encoding="utf-8")
    assert set(find_recordings(tmp_path)) == {"s1", "s2"}
    (tmp_path / "s1.avi").write_bytes(b"")
    with pytest.raises(LabelError, match="two recordings"):
        find_recordings(tmp_path)
    with pytest.raises(LabelError, match="not found"):
        find_recordings(tmp_path / "missing")


# ----------------------------------------------------------------------- CLI


@pytest.fixture
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Two labeled recordings, one per split, and a fake detector."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_detector_factory", lambda config: FakeDetector)
    rec = tmp_path / "recordings"
    rec.mkdir()
    # calib: lit at 5 s (TP), lit at 14 s but labeled as other_flame (FP), missed label (FN).
    write_video(rec / "calib.avi", 20.0, [(5.0, 7.0), (14.0, 16.0)])
    # test: one lighting, detected.
    write_video(rec / "test.avi", 10.0, [(3.0, 5.0)])
    (rec / "labels.csv").write_text(
        "session_id,event_start,event_end,type,notes\n"
        "calib,0:00:04,0:00:07,lighting,\n"
        "calib,0:00:14,0:00:16,other_flame,candle\n"
        "calib,0:00:18,0:00:19,lighting,not visible\n"
        "test,3,5,lighting,\n",
        encoding="utf-8",
    )
    (rec / "splits.csv").write_text(
        "session_id,split\ncalib,calibration\ntest,test\n", encoding="utf-8"
    )
    (tmp_path / "eval.yaml").write_text("events:\n  cooldown_s: 5\n", encoding="utf-8")
    return tmp_path


def _evaluate(*extra: str) -> int:
    return main(["evaluate", "--config", "eval.yaml", "--recordings", "recordings", *extra])


def _report(dataset: Path, split: str) -> dict:
    (path,) = (dataset / "reports" / "evaluation").glob(f"evaluation_{split}_*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_evaluate_defaults_to_the_calibration_split(
    dataset: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _evaluate() == EXIT_OK
    data = _report(dataset, "calibration")
    assert [s["session_id"] for s in data["sessions"]] == ["calib"]
    total = data["total"]
    assert (total["tp"], total["fp"], total["fn"]) == (1, 1, 1)
    assert total["fp_by_type"] == {"other_flame": 1}
    assert total["observed_hours"] == pytest.approx(20 / 3600, abs=1e-4)
    out = capsys.readouterr().out
    assert "| **total** | calibration |" in out and "Reports written to" in out
    (pred_csv,) = (dataset / "reports" / "evaluation").glob("*_predictions.csv")
    assert pred_csv.read_text(encoding="utf-8").startswith("session_id,time_s,confidence\ncalib,")
    assert not (dataset / "recordings" / cli.TEST_MARKER).exists()


def test_evaluate_all_splits(dataset: Path) -> None:
    assert _evaluate("--split", "all") == EXIT_OK
    data = _report(dataset, "all")
    assert data["total"]["tp"] == 2
    assert set(data["split_totals"]) == {"calibration", "test"}


def test_test_split_can_be_evaluated_only_once(
    dataset: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _evaluate("--split", "test") == EXIT_OK
    data = _report(dataset, "test")
    assert data["total"]["tp"] == 1 and data["total"]["fn"] == 0
    assert data["notes"] == ["first and only evaluation of the test split"]
    marker = json.loads((dataset / "recordings" / cli.TEST_MARKER).read_text(encoding="utf-8"))
    assert len(marker["runs"]) == 1

    assert _evaluate("--split", "test") == EXIT_USAGE
    assert "already evaluated" in capsys.readouterr().err

    assert _evaluate("--split", "test", "--allow-retest") == EXIT_OK
    reports = sorted((dataset / "reports" / "evaluation").glob("evaluation_test_*.json"))
    notes = [json.loads(p.read_text(encoding="utf-8"))["notes"] for p in reports]
    assert any("not an unbiased estimate" in n[0] for n in notes)
    marker = json.loads((dataset / "recordings" / cli.TEST_MARKER).read_text(encoding="utf-8"))
    assert len(marker["runs"]) == 2


def test_second_test_split_has_its_own_marker(
    dataset: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rec = dataset / "recordings"
    write_video(rec / "new.avi", 10.0, [(3.0, 5.0)])
    with (rec / "labels.csv").open("a", encoding="utf-8") as f:
        f.write("new,3,5,lighting,\n")
    (rec / "splits.csv").write_text(
        "session_id,split,lighting\ncalib,calibration,lamp\ntest,test,\nnew,test_2,dim\n",
        encoding="utf-8",
    )
    assert _evaluate("--split", "test") == EXIT_OK  # the first test split is used up
    assert _evaluate("--split", "test_2") == EXIT_OK
    data = _report(dataset, "test_2")
    assert [s["session_id"] for s in data["sessions"]] == ["new"]
    assert data["notes"] == ["first and only evaluation of the test_2 split"]
    assert data["sessions"][0]["lighting"] == "dim"
    assert (rec / cli.test_marker("test_2")).exists()
    assert _evaluate("--split", "test_2") == EXIT_USAGE
    assert "test_2 split was already evaluated" in capsys.readouterr().err


def test_evaluate_reports_totals_per_lighting(dataset: Path) -> None:
    (dataset / "recordings" / "splits.csv").write_text(
        "session_id,split,lighting\ncalib,calibration,lamp\ntest,calibration,daylight\n",
        encoding="utf-8",
    )
    assert _evaluate() == EXIT_OK
    data = _report(dataset, "calibration")
    assert set(data["lighting_totals"]) == {"daylight", "lamp"}
    assert data["lighting_totals"]["daylight"]["tp"] == 1
    (md,) = (dataset / "reports" / "evaluation").glob("evaluation_calibration_*.md")
    assert "| daylight | 1 | " in md.read_text(encoding="utf-8")


def test_no_lighting_table_without_conditions(dataset: Path) -> None:
    assert _evaluate() == EXIT_OK
    assert _report(dataset, "calibration")["lighting_totals"] == {}


def test_dataset_command(dataset: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["dataset", "--config", "eval.yaml", "--recordings", "recordings"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "| split | sessions | days | hours | lighting | other_flame |" in out
    assert "| calibration | 1 | 0 | 0.01 | 2 | 1 |" in out
    assert "calibration: no eat or phone labels" in out
    assert "test: 1 lighting labels, needs 6" in out

    assert _evaluate("--split", "test") == EXIT_OK
    capsys.readouterr()
    write_video(dataset / "recordings" / "extra.avi", 1.0, [])
    assert main(["dataset", "--config", "eval.yaml", "--recordings", "recordings"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "video not in the split file: extra" in out
    assert "Already evaluated, not checked: test" in out
    assert "test: 1 lighting labels" not in out


def test_dataset_command_reports_bad_files(
    dataset: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (dataset / "recordings" / "splits.csv").unlink()
    assert main(["dataset", "--config", "eval.yaml", "--recordings", "recordings"]) == EXIT_USAGE
    assert "splits.csv" in capsys.readouterr().err


def test_evaluate_without_split_file_uses_all(dataset: Path) -> None:
    (dataset / "recordings" / "splits.csv").unlink()
    assert _evaluate() == EXIT_OK
    assert _report(dataset, "all")["total"]["tp"] == 2
    assert _evaluate("--split", "test") == EXIT_USAGE


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("missing_video", "no video for it"),
        ("unsplit_video", "is not in"),
        ("bad_label", "labels.csv:2"),
        ("no_labels", "labels.csv"),
    ],
)
def test_evaluate_input_errors(
    dataset: Path, capsys: pytest.CaptureFixture[str], change: str, message: str
) -> None:
    rec = dataset / "recordings"
    if change == "missing_video":
        (rec / "test.avi").unlink()
    elif change == "unsplit_video":
        write_video(rec / "extra.avi", 1.0, [])
    elif change == "bad_label":
        (rec / "labels.csv").write_text(
            "session_id,event_start,event_end,type,notes\ncalib,0:00:09,0:00:04,lighting,\n",
            encoding="utf-8",
        )
    else:
        (rec / "labels.csv").unlink()
    assert _evaluate() == EXIT_USAGE
    assert message in capsys.readouterr().err


def test_evaluate_empty_split(dataset: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (dataset / "recordings" / "splits.csv").write_text(
        "session_id,split\ncalib,test\ntest,test\n", encoding="utf-8"
    )
    assert _evaluate() == EXIT_USAGE
    assert "no recordings in the calibration split" in capsys.readouterr().err


def test_evaluate_needs_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    rec = tmp_path / "recordings"
    rec.mkdir()
    write_video(rec / "s.avi", 1.0, [])
    (rec / "labels.csv").write_text("session_id,event_start,event_end,type,notes\n", "utf-8")
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"landmarks:\n  model_dir: {(tmp_path / 'nomodels').as_posix()}\n", "utf-8")
    assert main(["evaluate", "--config", str(cfg), "--recordings", str(rec)]) == EXIT_USAGE
    assert "models download" in capsys.readouterr().err
