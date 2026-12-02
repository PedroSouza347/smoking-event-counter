"""Tests for smoking_counter.cli."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from smoking_counter.cli import EXIT_NOT_IMPLEMENTED, EXIT_OK, EXIT_USAGE, main
from smoking_counter.models import missing_models

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODELS_PRESENT = not missing_models(MODEL_DIR)


@pytest.fixture(autouse=True)
def _in_tmp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every CLI test in a temporary directory, so relative paths such as
    data/events.sqlite3 never touch the repository."""
    monkeypatch.chdir(tmp_path)


def _write_video(path: Path, frames: int = 30, fps: float = 30.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), i, dtype=np.uint8))
    writer.release()
    return path


def test_help_lists_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    for command in ("run", "analyze", "evaluate"):
        assert command in out
    assert "--config" in out
    assert "--log-level" in out


def test_command_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main([])
    assert info.value.code == 2


@pytest.mark.parametrize(("command", "issue"), [("evaluate", "#14")])
def test_unimplemented_commands(
    command: str, issue: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main([command, "--config", str(DEFAULT_YAML)])
    assert code == EXIT_NOT_IMPLEMENTED
    assert issue in capsys.readouterr().err


def test_invalid_config_exits_with_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("capture:\n  target_fps: -1\n", encoding="utf-8")
    code = main(["--config", str(bad), "run"])
    assert code == EXIT_USAGE
    assert "capture.target_fps" in capsys.readouterr().err


def test_missing_config_exits_with_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["run", "--config", str(tmp_path / "missing.yaml")])
    assert code == EXIT_USAGE
    assert "not found" in capsys.readouterr().err


def test_config_option_after_subcommand_and_local_override(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A local.yaml next to the config is merged automatically.
    video = _write_video(tmp_path / "clip.avi")
    (tmp_path / "default.yaml").write_text("capture:\n  target_fps: 10\n", encoding="utf-8")
    (tmp_path / "local.yaml").write_text(
        f"capture:\n  stream_url: '{video.as_posix()}'\n", encoding="utf-8"
    )
    code = main(
        [
            "run",
            "--no-landmarks",
            "--config",
            str(tmp_path / "default.yaml"),
            "--log-level",
            "warning",
        ]
    )
    assert code == EXIT_OK
    out = capsys.readouterr().out
    # 30 frames at 30 FPS subsampled to 10 FPS -> 10 frames.
    assert "done:" in out
    assert "emitted=10 " in out
    assert "gate_open=" in out  # motion gate statistics are reported


def test_run_source_option_overrides_stream_url(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = _write_video(tmp_path / "clip.avi", frames=15, fps=15.0)
    code = main(
        [
            "--config",
            str(DEFAULT_YAML),
            "run",
            "--no-landmarks",
            "--source",
            str(video),
            "--seconds",
            "5",
        ]
    )
    assert code == EXIT_OK
    assert "emitted=15 " in capsys.readouterr().out


def test_run_missing_video_file_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "--config",
            str(DEFAULT_YAML),
            "run",
            "--no-landmarks",
            "--source",
            str(tmp_path / "missing.mp4"),
        ]
    )
    assert code == 1
    assert "Cannot open video file" in capsys.readouterr().err


def test_run_without_models_explains_how_to_get_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = _write_video(tmp_path / "clip.avi")
    cfg = _config_with_model_dir(tmp_path, tmp_path / "none")
    code = main(["run", "--config", str(cfg), "--source", str(video)])
    assert code == EXIT_USAGE
    assert "smoking-counter models download" in capsys.readouterr().err


def test_models_status_reports_missing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _config_with_model_dir(tmp_path, tmp_path / "none")
    code = main(["models", "status", "--config", str(cfg)])
    out = capsys.readouterr().out
    assert code == 1
    assert "hand_landmarker.task" in out and "MISSING" in out


@pytest.mark.skipif(not MODELS_PRESENT, reason="MediaPipe models not downloaded")
def test_run_with_landmarks_on_video(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    video = _write_video(tmp_path / "clip.avi", frames=15, fps=15.0)
    cfg = _config_with_model_dir(tmp_path, MODEL_DIR)
    code = main(["run", "--config", str(cfg), "--source", str(video), "--always-infer"])
    out = capsys.readouterr().out
    assert code == EXIT_OK
    assert "inferred=15 " in out  # every frame went through landmark detection
    assert "face=0%" in out  # synthetic frames contain no face


def _config_with_model_dir(tmp_path: Path, model_dir: Path) -> Path:
    cfg = tmp_path / "c.yaml"
    lines = ["landmarks:", f"  model_dir: '{model_dir.as_posix()}'", ""]
    cfg.write_text("\n".join(lines), encoding="utf-8")
    return cfg


# ---------------------------------------------------------------- storage

MEDIA_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".mp4", ".avi", ".mkv", ".mov", ".webm"}


def _files(root: Path) -> set[Path]:
    return {p for p in root.rglob("*") if p.is_file()}


def test_run_saves_session_and_writes_no_images(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from smoking_counter.storage import EventStore

    video = _write_video(tmp_path / "clip.avi", frames=15, fps=15.0)
    before = _files(tmp_path)
    code = main(["--config", str(DEFAULT_YAML), "run", "--no-landmarks", "--source", str(video)])
    assert code == EXIT_OK
    new_files = _files(tmp_path) - before
    # Privacy mode (the default): only the database, no image or video anywhere.
    assert not [p for p in new_files if p.suffix.lower() in MEDIA_SUFFIXES]
    assert not (tmp_path / "recordings").exists()
    db = tmp_path / "data" / "events.sqlite3"
    assert db in new_files
    with EventStore(db) as store:
        (session,) = store.sessions()
    assert session.end_reason == "finished"
    assert session.frames == 15
    assert session.source == "clip.avi"  # file name only


def test_run_no_store_writes_nothing(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "clip.avi")
    before = _files(tmp_path)
    args = ["--config", str(DEFAULT_YAML), "run", "--no-landmarks", "--no-store"]
    assert main([*args, "--source", str(video)]) == EXIT_OK
    assert _files(tmp_path) == before


def test_run_records_frames_only_when_opted_in(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "clip.avi", frames=15, fps=15.0)
    cfg = tmp_path / "rec.yaml"
    cfg.write_text(
        "privacy:\n  privacy_mode: false\n  record_frames: true\n"
        f"storage:\n  recordings_dir: '{(tmp_path / 'rec').as_posix()}'\n",
        encoding="utf-8",
    )
    code = main(["run", "--config", str(cfg), "--no-landmarks", "--source", str(video)])
    assert code == EXIT_OK
    (recording,) = (tmp_path / "rec").iterdir()
    assert recording.suffix == ".mp4" and recording.name.startswith("session_1_")
    cap = cv2.VideoCapture(str(recording))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 15
    cap.release()


def test_events_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from smoking_counter.storage import EventStore

    assert main(["events", "--config", str(DEFAULT_YAML)]) == EXIT_OK
    assert "No database yet" in capsys.readouterr().out

    with EventStore(tmp_path / "data" / "events.sqlite3") as store:
        sid = store.start_session("http://phone:4747/video", "abc", 1_700_000_000.0)
        store.insert_event(1_700_000_100.0, 0.75, {"flame_frames": 3}, "abc", sid)
        store.end_session(sid, 1_700_003_600.0, 100)
    assert main(["events", "--config", str(DEFAULT_YAML)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "sessions: 1, observed: 1.00 h, events: 1" in out
    assert "confidence=0.75" in out and '"flame_frames": 3' in out


def test_analyze_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from datetime import datetime

    from smoking_counter.storage import EventStore

    assert main(["analyze", "--config", str(DEFAULT_YAML)]) == EXIT_OK
    assert "No database yet" in capsys.readouterr().out

    def wall(text: str) -> float:
        return datetime.fromisoformat(text).timestamp()

    with EventStore(tmp_path / "data" / "events.sqlite3") as store:
        sid = store.start_session("phone", "h", wall("2026-03-02 08:00"))
        store.insert_event(wall("2026-03-02 09:00"), 0.7, {}, "h", sid)
        store.end_session(sid, wall("2026-03-02 10:00"), 0)
    args = ["analyze", "--config", str(DEFAULT_YAML), "--export", "out.csv", "--chart"]
    assert main(args) == EXIT_OK
    out = capsys.readouterr().out
    assert "2026-03-02" in out
    assert "total: 1 events in 2.00 observed hours over 1 days; 0.50 per observed hour" in out
    assert (
        (tmp_path / "out.csv")
        .read_text(encoding="utf-8")
        .startswith("date,events,observed_hours,events_per_hour")
    )
    assert (tmp_path / "reports" / "events_by_day.png").exists()

    assert main(["analyze", "--config", str(DEFAULT_YAML), "--by", "hour"]) == EXIT_OK
    assert "hour" in capsys.readouterr().out


def test_analyze_rejects_bad_dates(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["analyze", "--config", str(DEFAULT_YAML), "--from", "02/03/2026"])
    assert "YYYY-MM-DD" in capsys.readouterr().err
    args = ["analyze", "--config", str(DEFAULT_YAML), "--from", "2026-03-05", "--to", "2026-03-01"]
    assert main(args) == EXIT_USAGE
