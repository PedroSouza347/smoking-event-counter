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


@pytest.mark.parametrize(("command", "issue"), [("analyze", "#12"), ("evaluate", "#14")])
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
