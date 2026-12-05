"""Tests for smoking_counter.config."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from smoking_counter.config import (
    Config,
    ConfigError,
    HSVRange,
    find_local_override,
    load_config,
)

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _all_leaf_values(obj: object) -> list[object]:
    if dataclasses.is_dataclass(obj):
        out: list[object] = []
        for f in dataclasses.fields(obj):
            out += _all_leaf_values(getattr(obj, f.name))
        return out
    return [obj]


def test_default_yaml_loads_with_all_keys_populated() -> None:
    cfg = load_config(DEFAULT_YAML)
    assert isinstance(cfg, Config)
    assert all(v is not None for v in _all_leaf_values(cfg))
    assert cfg.capture.target_fps == 15.0
    assert cfg.capture.resolution == (640, 480)
    assert cfg.flame.hsv_ranges == (HSVRange((0, 150, 220), (30, 255, 255)),)
    assert cfg.privacy.privacy_mode is True
    assert cfg.privacy.record_frames is False


def test_default_yaml_matches_code_defaults() -> None:
    # Keeps configs/default.yaml and the dataclass defaults in sync.
    assert load_config(DEFAULT_YAML) == Config()


def test_partial_file_uses_defaults(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", "capture:\n  target_fps: 10\n")
    cfg = load_config(path)
    assert cfg.capture.target_fps == 10.0
    assert isinstance(cfg.capture.target_fps, float)
    assert cfg.capture.resolution == (640, 480)
    assert cfg.events == Config().events


def test_empty_file_gives_defaults(tmp_path: Path) -> None:
    assert load_config(_write(tmp_path / "c.yaml", "")) == Config()


def test_negative_fps_error_names_the_key(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", "capture:\n  target_fps: -1\n")
    with pytest.raises(ConfigError, match=r"capture\.target_fps: must be > 0 \(got -1\.0\)"):
        load_config(path)


def test_wrong_type_error_names_the_key(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", "capture:\n  target_fps: fast\n")
    with pytest.raises(ConfigError, match=r"capture\.target_fps: expected a number"):
        load_config(path)


def test_bool_is_not_accepted_as_number(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", "events:\n  cooldown_s: true\n")
    with pytest.raises(ConfigError, match=r"events\.cooldown_s"):
        load_config(path)


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", "capture:\n  target_fsp: 15\n")
    with pytest.raises(ConfigError, match=r"Unknown config key\(s\): capture\.target_fsp"):
        load_config(path)


def test_unknown_section_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", "camera:\n  url: x\n")
    with pytest.raises(ConfigError, match=r"camera"):
        load_config(path)


def test_resolution_needs_two_values(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", "capture:\n  resolution: [640]\n")
    with pytest.raises(ConfigError, match=r"capture\.resolution: expected 2 values"):
        load_config(path)


def test_privacy_mode_with_record_frames_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", "privacy:\n  privacy_mode: true\n  record_frames: true\n")
    with pytest.raises(ConfigError, match=r"privacy\.record_frames.*privacy_mode"):
        load_config(path)


def test_record_frames_allowed_when_privacy_mode_off(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", "privacy:\n  privacy_mode: false\n  record_frames: true\n")
    cfg = load_config(path)
    assert cfg.privacy.record_frames is True


def test_invalid_hsv_range_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "c.yaml",
        "flame:\n  hsv_ranges:\n    - lower: [200, 0, 0]\n      upper: [10, 255, 255]\n",
    )
    with pytest.raises(ConfigError) as info:
        load_config(path)
    message = str(info.value)
    assert "flame.hsv_ranges[0].lower: H must be 0-179" in message
    assert "flame.hsv_ranges[0]: lower must be <= upper" in message


def test_hsv_range_missing_upper_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", "flame:\n  hsv_ranges:\n    - lower: [0, 0, 0]\n")
    with pytest.raises(ConfigError, match=r"flame\.hsv_ranges\[0\]"):
        load_config(path)


def test_all_errors_reported_together(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "c.yaml",
        "capture:\n  target_fps: 0\nmotion_gate:\n  method: magic\n",
    )
    with pytest.raises(ConfigError) as info:
        load_config(path)
    assert "capture.target_fps" in str(info.value)
    assert "motion_gate.method" in str(info.value)


def test_override_merges_on_top(tmp_path: Path) -> None:
    base = _write(tmp_path / "base.yaml", "capture:\n  target_fps: 15\n  resolution: [320, 240]\n")
    local = _write(
        tmp_path / "local.yaml", 'capture:\n  stream_url: "http://10.0.0.5:4747/video"\n'
    )
    cfg = load_config(base, local)
    assert cfg.capture.stream_url == "http://10.0.0.5:4747/video"
    assert cfg.capture.resolution == (320, 240)  # kept from base
    assert cfg.capture.target_fps == 15.0


def test_override_is_validated(tmp_path: Path) -> None:
    base = _write(tmp_path / "base.yaml", "")
    local = _write(tmp_path / "local.yaml", "capture:\n  target_fps: -5\n")
    with pytest.raises(ConfigError, match=r"capture\.target_fps"):
        load_config(base, local)


def test_find_local_override(tmp_path: Path) -> None:
    base = _write(tmp_path / "default.yaml", "")
    assert find_local_override(base) is None
    local = _write(tmp_path / "local.yaml", "")
    assert find_local_override(base) == local
    assert find_local_override(local) is None  # never merges a file onto itself


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_invalid_yaml_raises_config_error(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", "capture: [unclosed\n")
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_config(path)


def test_config_is_immutable() -> None:
    cfg = Config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.capture.target_fps = 30  # type: ignore[misc]
