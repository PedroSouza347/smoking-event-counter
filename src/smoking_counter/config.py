"""Configuration loading.

Loads a YAML file (see ``configs/default.yaml``) into typed, immutable
dataclasses and validates it. An optional override file (for example
``configs/local.yaml``, which is git-ignored) can be merged on top, so personal
values such as the phone's stream URL never need to be committed.

Rules:

* Keys missing from the file take the defaults defined here, which mirror
  ``configs/default.yaml``.
* Unknown keys are rejected, so a typo does not silently fall back to a default.
* Every error names the full key, for example ``capture.target_fps``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml

LOCAL_OVERRIDE_NAME = "local.yaml"
"""File name looked up next to the main config for personal overrides."""


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed or invalid."""


# --------------------------------------------------------------------------- schema


@dataclass(frozen=True)
class CaptureConfig:
    stream_url: str = "http://192.168.0.10:4747/video"
    target_fps: float = 15.0
    resolution: tuple[int, int] = (640, 480)
    reconnect_interval_s: float = 2.0
    stall_timeout_s: float = 3.0


@dataclass(frozen=True)
class MotionGateConfig:
    method: str = "mog2"
    motion_threshold: float = 0.01
    hold_s: float = 1.0


@dataclass(frozen=True)
class LandmarksConfig:
    model_dir: str = "models"
    max_hands: int = 2
    min_hand_confidence: float = 0.5
    min_face_confidence: float = 0.5


@dataclass(frozen=True)
class FeaturesConfig:
    hand_to_mouth_threshold: float = 0.6
    smoothing_window: int = 3
    hysteresis: float = 1.25
    face_memory_s: float = 0.5


@dataclass(frozen=True)
class HSVRange:
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]


@dataclass(frozen=True)
class FlameConfig:
    hsv_ranges: tuple[HSVRange, ...] = (HSVRange(lower=(0, 120, 200), upper=(35, 255, 255)),)
    min_blob_area: int = 4
    max_blob_area: int = 1500
    core_value: int = 245
    min_peak_value: int = 240
    min_color_fraction: float = 0.2
    min_fill_ratio: float = 0.3
    roi_face_widths: float = 1.0
    hand_margin_face_widths: float = 0.5


@dataclass(frozen=True)
class EventsConfig:
    event_window_s: float = 3.0
    cooldown_s: float = 60.0
    min_flame_frames: int = 3
    max_flame_gap_s: float = 0.5
    max_hand_distance: float = 1.0


@dataclass(frozen=True)
class PrivacyConfig:
    privacy_mode: bool = True
    record_frames: bool = False


@dataclass(frozen=True)
class DebugConfig:
    overlay: bool = False


@dataclass(frozen=True)
class StorageConfig:
    database_path: str = "data/events.sqlite3"
    recordings_dir: str = "recordings"
    heartbeat_s: float = 30.0


@dataclass(frozen=True)
class Config:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    motion_gate: MotionGateConfig = field(default_factory=MotionGateConfig)
    landmarks: LandmarksConfig = field(default_factory=LandmarksConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    flame: FlameConfig = field(default_factory=FlameConfig)
    events: EventsConfig = field(default_factory=EventsConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)


MOTION_GATE_METHODS = ("mog2", "frame_diff")
HSV_MAX = (179, 255, 255)  # OpenCV scale for H, S, V


# --------------------------------------------------------------------------- loading


def load_config(path: str | Path, override: str | Path | None = None) -> Config:
    """Load, merge and validate configuration.

    Args:
        path: Main YAML file.
        override: Optional YAML file whose values replace those in ``path``.
            Nested sections are merged key by key; lists are replaced whole.

    Raises:
        ConfigError: if a file cannot be read or any value is invalid.
    """
    data = _read_yaml(Path(path))
    if override is not None:
        data = _deep_merge(data, _read_yaml(Path(override)))
    config = _build(Config, data, "")
    _validate(config)
    return config


def with_overrides(config: Config, overrides: dict[str, Any]) -> Config:
    """Return ``config`` with ``overrides`` merged on top, validated like a file.

    ``overrides`` has the same shape as a YAML override file, for example
    ``{"events": {"cooldown_s": 30}}``.
    """
    data = _deep_merge(dataclasses.asdict(config), overrides)
    merged = _build(Config, data, "")
    _validate(merged)
    return merged


def find_local_override(config_path: str | Path) -> Path | None:
    """Return ``local.yaml`` next to ``config_path`` if it exists."""
    candidate = Path(config_path).parent / LOCAL_OVERRIDE_NAME
    if candidate.is_file() and candidate.resolve() != Path(config_path).resolve():
        return candidate
    return None


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"Config file not found: {path}") from None
    except OSError as exc:
        raise ConfigError(f"Cannot read config file {path}: {exc}") from None
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping of sections")
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _join(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def _type_name(value: Any) -> str:
    return "null" if value is None else type(value).__name__


def _build(cls: type, data: Any, prefix: str) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        where = prefix or "config"
        raise ConfigError(f"{where}: expected a mapping, got {_type_name(data)}")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        keys = ", ".join(_join(prefix, str(k)) for k in unknown)
        raise ConfigError(f"Unknown config key(s): {keys}")
    hints = get_type_hints(cls)
    kwargs = {key: _convert(value, hints[key], _join(prefix, key)) for key, value in data.items()}
    try:
        return cls(**kwargs)
    except TypeError as exc:  # missing required field, e.g. hsv range without "upper"
        raise ConfigError(f"{prefix}: {exc}") from None


def _convert(value: Any, tp: Any, key: str) -> Any:
    if dataclasses.is_dataclass(tp):
        return _build(tp, value, key)
    origin = get_origin(tp)
    if origin is tuple:
        args = get_args(tp)
        if not isinstance(value, list | tuple):
            raise ConfigError(f"{key}: expected a list, got {_type_name(value)}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert(v, args[0], f"{key}[{i}]") for i, v in enumerate(value))
        if len(value) != len(args):
            raise ConfigError(f"{key}: expected {len(args)} values, got {len(value)}")
        return tuple(
            _convert(v, t, f"{key}[{i}]") for i, (v, t) in enumerate(zip(value, args, strict=True))
        )
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{key}: expected true or false, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{key}: expected an integer, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"{key}: expected a number, got {value!r}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{key}: expected a string, got {value!r}")
        return value
    raise ConfigError(f"{key}: unsupported type {tp}")  # pragma: no cover


# ------------------------------------------------------------------------ validation


def _validate(cfg: Config) -> None:
    errors: list[str] = []

    def check(ok: bool, key: str, message: str, value: Any) -> None:
        if not ok:
            errors.append(f"{key}: {message} (got {value!r})")

    c = cfg.capture
    check(bool(c.stream_url.strip()), "capture.stream_url", "must not be empty", c.stream_url)
    check(c.target_fps > 0, "capture.target_fps", "must be > 0", c.target_fps)
    check(
        all(v > 0 for v in c.resolution),
        "capture.resolution",
        "width and height must be > 0",
        list(c.resolution),
    )
    check(
        c.reconnect_interval_s > 0,
        "capture.reconnect_interval_s",
        "must be > 0",
        c.reconnect_interval_s,
    )
    check(c.stall_timeout_s > 0, "capture.stall_timeout_s", "must be > 0", c.stall_timeout_s)

    m = cfg.motion_gate
    check(
        m.method in MOTION_GATE_METHODS,
        "motion_gate.method",
        f"must be one of {', '.join(MOTION_GATE_METHODS)}",
        m.method,
    )
    check(
        0 <= m.motion_threshold <= 1,
        "motion_gate.motion_threshold",
        "must be between 0 and 1",
        m.motion_threshold,
    )
    check(m.hold_s >= 0, "motion_gate.hold_s", "must be >= 0", m.hold_s)

    lm = cfg.landmarks
    check(bool(lm.model_dir.strip()), "landmarks.model_dir", "must not be empty", lm.model_dir)
    check(1 <= lm.max_hands <= 4, "landmarks.max_hands", "must be between 1 and 4", lm.max_hands)
    for key in ("min_hand_confidence", "min_face_confidence"):
        value = getattr(lm, key)
        check(0 <= value <= 1, f"landmarks.{key}", "must be between 0 and 1", value)

    check(
        cfg.features.hand_to_mouth_threshold > 0,
        "features.hand_to_mouth_threshold",
        "must be > 0",
        cfg.features.hand_to_mouth_threshold,
    )
    fe = cfg.features
    check(
        1 <= fe.smoothing_window <= 30,
        "features.smoothing_window",
        "must be between 1 and 30",
        fe.smoothing_window,
    )
    check(fe.hysteresis >= 1, "features.hysteresis", "must be >= 1", fe.hysteresis)
    check(fe.face_memory_s >= 0, "features.face_memory_s", "must be >= 0", fe.face_memory_s)

    f = cfg.flame
    check(len(f.hsv_ranges) > 0, "flame.hsv_ranges", "must contain at least one range", [])
    for i, r in enumerate(f.hsv_ranges):
        for name, bound in (("lower", r.lower), ("upper", r.upper)):
            check(
                all(0 <= v <= mx for v, mx in zip(bound, HSV_MAX, strict=True)),
                f"flame.hsv_ranges[{i}].{name}",
                "H must be 0-179, S and V 0-255",
                list(bound),
            )
        check(
            all(lo <= hi for lo, hi in zip(r.lower, r.upper, strict=True)),
            f"flame.hsv_ranges[{i}]",
            "lower must be <= upper for H, S and V",
            {"lower": list(r.lower), "upper": list(r.upper)},
        )
    check(f.min_blob_area >= 1, "flame.min_blob_area", "must be >= 1", f.min_blob_area)
    check(
        f.max_blob_area >= f.min_blob_area,
        "flame.max_blob_area",
        "must be >= flame.min_blob_area",
        f.max_blob_area,
    )
    for name in ("core_value", "min_peak_value"):
        v = getattr(f, name)
        check(0 <= v <= 255, f"flame.{name}", "must be between 0 and 255", v)
    for name in ("min_color_fraction", "min_fill_ratio"):
        v = getattr(f, name)
        check(0 <= v <= 1, f"flame.{name}", "must be between 0 and 1", v)
    check(f.roi_face_widths > 0, "flame.roi_face_widths", "must be > 0", f.roi_face_widths)
    check(
        f.hand_margin_face_widths >= 0,
        "flame.hand_margin_face_widths",
        "must be >= 0",
        f.hand_margin_face_widths,
    )

    e = cfg.events
    check(e.event_window_s > 0, "events.event_window_s", "must be > 0", e.event_window_s)
    check(e.cooldown_s >= 0, "events.cooldown_s", "must be >= 0", e.cooldown_s)
    check(e.min_flame_frames >= 1, "events.min_flame_frames", "must be >= 1", e.min_flame_frames)
    check(e.max_flame_gap_s > 0, "events.max_flame_gap_s", "must be > 0", e.max_flame_gap_s)
    check(
        e.max_hand_distance > 0,
        "events.max_hand_distance",
        "must be > 0",
        e.max_hand_distance,
    )

    p = cfg.privacy
    check(
        not (p.privacy_mode and p.record_frames),
        "privacy.record_frames",
        "cannot be true while privacy.privacy_mode is true; "
        "set privacy_mode: false to opt in to frame recording",
        p.record_frames,
    )

    check(
        bool(cfg.storage.database_path.strip()),
        "storage.database_path",
        "must not be empty",
        cfg.storage.database_path,
    )
    check(
        bool(cfg.storage.recordings_dir.strip()),
        "storage.recordings_dir",
        "must not be empty",
        cfg.storage.recordings_dir,
    )
    check(
        0 < cfg.storage.heartbeat_s <= 60,
        "storage.heartbeat_s",
        "must be between 0 and 60 (sessions silent for 120 s are treated as interrupted)",
        cfg.storage.heartbeat_s,
    )

    if errors:
        raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(errors))
