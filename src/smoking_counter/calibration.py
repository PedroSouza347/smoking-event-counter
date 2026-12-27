"""Threshold calibration by grid search on the calibration split (#15).

The search is split in two stages so a large grid stays affordable:

1. **Tracks** (:func:`extract_track`, slow, once per recording): every frame is
   read and the motion gate, landmark detection and hand-to-mouth proximity
   run with the base configuration, exactly as in
   :class:`~smoking_counter.pipeline.Pipeline`. On every frame with landmarks,
   the flame detector runs once for **each flame setting of the grid**. Only
   numbers are kept: time, smoothed distance and, per flame setting, flame
   yes/no and confidence. Tracks are cached in the output folder.
2. **Replay** (:func:`replay`, fast): for each combination of a flame setting
   and event settings, the per-frame signals are fed to a new
   :class:`~smoking_counter.event_fsm.LightingEventFSM`, and the predictions
   are scored with :mod:`smoking_counter.evaluation`.

Grid keys may be any key of the ``flame`` and ``events`` sections. Keys of
``features`` are not searched: they change the landmarks stage. Note that
``features.hand_to_mouth_threshold`` does not change which events are counted
(it only drives the "approach" log and the overlay); the hand distance that
counts is ``events.max_hand_distance``.

Selection (:func:`select`): the highest F1 among settings with at most
``fp_cap`` false positives per hour; ties go to fewer false positives per hour,
then higher recall, then fewer changes from the base configuration (so the
current values stay when the data cannot tell settings apart), then the earlier
grid entry. If no setting meets the cap, the same order is applied to all
settings (highest F1, then fewest false positives per hour) and the result is
flagged as not meeting the cap.

Run it with ``python scripts/calibrate.py``; see ``docs/METHODOLOGY.md``
section 8.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import logging
import pickle
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from smoking_counter.config import Config, ConfigError, load_config, with_overrides
from smoking_counter.evaluation import (
    Label,
    LabelError,
    Metrics,
    Prediction,
    find_recordings,
    load_labels,
    load_splits,
    match_session,
)
from smoking_counter.frame_times import FrameTimes, times_path
from smoking_counter.storage import config_hash

logger = logging.getLogger(__name__)

SEARCHABLE_SECTIONS = ("flame", "events")
DEFAULT_FP_CAP = 0.5
CACHE_VERSION = 1

Overrides = dict[str, dict[str, Any]]


# ----------------------------------------------------------------------- grid


@dataclass(frozen=True)
class Grid:
    """Values to try for each searched key, per section."""

    flame: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    events: Mapping[str, Sequence[Any]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path, base: Config) -> Grid:
        """Read a grid YAML file and check every value against the config schema."""
        path = Path(path)
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"cannot read grid {path}: {exc}") from None
        return cls.from_dict(data, base)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], base: Config) -> Grid:
        unknown = sorted(set(data) - set(SEARCHABLE_SECTIONS))
        if unknown:
            allowed = " or ".join(SEARCHABLE_SECTIONS)
            raise ConfigError(f"grid sections must be {allowed}, got {', '.join(unknown)}")
        sections: dict[str, dict[str, list[Any]]] = {}
        for section in SEARCHABLE_SECTIONS:
            values = data.get(section) or {}
            if not isinstance(values, Mapping):
                raise ConfigError(f"grid {section}: expected a mapping of key: [values]")
            sections[section] = {}
            for key, options in values.items():
                if not isinstance(options, list) or not options:
                    raise ConfigError(f"grid {section}.{key}: expected a non-empty list of values")
                for option in options:  # validates names, types and ranges
                    with_overrides(base, {section: {key: option}})
                sections[section][key] = list(options)
        return cls(flame=sections["flame"], events=sections["events"])

    def flame_settings(self) -> list[dict[str, Any]]:
        return _product(self.flame)

    def event_settings(self) -> list[dict[str, Any]]:
        return _product(self.events)

    @property
    def size(self) -> int:
        return len(self.flame_settings()) * len(self.event_settings())


def _product(options: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    keys = list(options)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*options.values())]


def _key(setting: Mapping[str, Any]) -> str:
    return json.dumps(setting, sort_keys=True)


# --------------------------------------------------------------------- tracks


@dataclass
class Track:
    """Per-frame signals of one recording, for every flame setting of a grid."""

    session_id: str
    duration_s: float
    timestamps: list[float] = field(default_factory=list)
    """Time of every frame on which landmark detection ran."""
    distances: list[float | None] = field(default_factory=list)
    flames: dict[str, tuple[list[bool], list[float]]] = field(default_factory=dict)
    """Flame setting (JSON) -> per-frame (present, confidence)."""
    frame_times: FrameTimes | None = None
    """Real frame times of the recording; None when timestamps are video positions."""


def extract_track(
    path: str | Path,
    base: Config,
    flame_settings: Sequence[Mapping[str, Any]],
    detector_factory: Callable[[], Any],
    session_id: str | None = None,
) -> Track:
    """Read a recording once and compute the signals for every flame setting."""
    from smoking_counter.capture import FrameSource
    from smoking_counter.pipeline import Pipeline, build_flame_detector, detect_flame

    path = Path(path)
    variants = []
    for setting in flame_settings:
        config = with_overrides(base, {"flame": dict(setting)})
        variants.append((_key(setting), config, build_flame_detector(config)))
    track = Track(session_id or path.stem, 0.0)
    track.flames = {key: ([], []) for key, _, _ in variants}

    detector = detector_factory()
    pipeline = Pipeline(base, detector)
    cap = base.capture
    src = FrameSource(str(path), target_fps=cap.target_fps, resolution=cap.resolution)
    try:
        src.start()
        for frame in src:
            out = pipeline.observe(frame.image, frame.timestamp)
            if out.landmarks is None or out.feature is None:
                continue
            track.timestamps.append(frame.timestamp)
            track.distances.append(out.feature.smoothed)
            for key, config, flame_detector in variants:
                image, landmarks, feature = frame.image, out.landmarks, out.feature
                flame = detect_flame(flame_detector, config, image, landmarks, feature)
                present, confidence = track.flames[key]
                present.append(flame.present)
                confidence.append(flame.confidence)
        track.duration_s = src.file_duration_s
        track.frame_times = src.file_times
    finally:
        src.stop()
        detector.close()
    return track


def _cache_key(path: Path, base: Config, flame_settings: Sequence[Mapping[str, Any]]) -> str:
    stat = path.stat()
    stage1 = {
        section: getattr(base, section)
        for section in ("capture", "motion_gate", "landmarks", "features", "flame")
    }
    data = {
        "version": CACHE_VERSION,
        "file": [path.name, stat.st_size, stat.st_mtime_ns],
        "base": config_hash(stage1),
        "flame": sorted(_key(s) for s in flame_settings),
    }
    times = times_path(path)
    if times.is_file():  # keys of recordings without frame times stay the same
        data["times"] = hashlib.sha256(times.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def load_or_extract(
    path: Path,
    base: Config,
    flame_settings: Sequence[Mapping[str, Any]],
    detector_factory: Callable[[], Any],
    cache_dir: Path | None,
) -> Track:
    """:func:`extract_track`, reusing a cached result for the same video and settings.

    The cache holds only numbers derived from the video (no images). It is in
    the git-ignored output folder and is deleted with it.
    """
    cache = None
    if cache_dir is not None:
        cache = cache_dir / f"{path.stem}_{_cache_key(path, base, flame_settings)}.pkl"
        if cache.is_file():
            with cache.open("rb") as f:
                track = pickle.load(f)  # our own file, written below
            logger.info("%s: cached track (%d frames)", path.stem, len(track.timestamps))
            return track
    started = time.monotonic()
    track = extract_track(path, base, flame_settings, detector_factory)
    logger.info(
        "%s: %.1f min of video, %d frames with landmarks, %.0f s",
        path.stem,
        track.duration_s / 60,
        len(track.timestamps),
        time.monotonic() - started,
    )
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("wb") as f:
            pickle.dump(track, f)
    return track


# --------------------------------------------------------------------- replay


def replay(track: Track, flame_key: str, events: Config) -> list[Prediction]:
    """Predictions for one flame setting and the event settings in ``events``."""
    from smoking_counter.event_fsm import FrameSignals
    from smoking_counter.pipeline import build_fsm

    fsm = build_fsm(events)
    present, confidence = track.flames[flame_key]
    predictions = []
    for t, d, p, c in zip(track.timestamps, track.distances, present, confidence, strict=True):
        event = fsm.update(FrameSignals(t, d, p, c))
        if event is not None:
            times = track.frame_times
            video_t = event.timestamp if times is None else times.video_position(event.timestamp)
            predictions.append(Prediction(track.session_id, video_t, event.confidence))
    return predictions


@dataclass(frozen=True)
class Trial:
    index: int
    """Position in the grid (ties are broken in grid order)."""
    overrides: Overrides
    metrics: Metrics
    changes: int = 0
    """Number of searched values that differ from the base configuration."""

    def meets(self, fp_cap: float) -> bool:
        fph = self.metrics.fp_per_hour
        return fph is not None and fph <= fp_cap


def search(
    tracks: Sequence[Track], labels: Iterable[Label], base: Config, grid: Grid
) -> list[Trial]:
    """Score every combination of the grid on the tracks."""
    labels_by_session: dict[str, list[Label]] = {t.session_id: [] for t in tracks}
    for label in labels:
        if label.session_id in labels_by_session:
            labels_by_session[label.session_id].append(label)
    trials = []
    event_settings = grid.event_settings()
    for flame_setting in grid.flame_settings():
        flame_key = _key(flame_setting)
        for event_setting in event_settings:
            overrides: Overrides = {"flame": dict(flame_setting), "events": dict(event_setting)}
            config = with_overrides(base, overrides)
            total = Metrics()
            for track in tracks:
                predictions = replay(track, flame_key, config)
                match = match_session(predictions, labels_by_session[track.session_id])
                total = total + Metrics.from_match(match, track.duration_s)
            changes = sum(
                getattr(getattr(config, section), key) != getattr(getattr(base, section), key)
                for section, values in overrides.items()
                for key in values
            )
            trials.append(Trial(len(trials), overrides, total, changes))
    return trials


def select(trials: Sequence[Trial], fp_cap: float = DEFAULT_FP_CAP) -> tuple[Trial, bool]:
    """The chosen trial and whether it meets the false-positive cap."""
    if not trials:
        raise ValueError("no trials")

    def f1(t: Trial) -> float:
        return t.metrics.f1 if t.metrics.f1 is not None else -1.0

    def fph(t: Trial) -> float:
        return t.metrics.fp_per_hour if t.metrics.fp_per_hour is not None else float("inf")

    def recall(t: Trial) -> float:
        return t.metrics.recall if t.metrics.recall is not None else -1.0

    def order(t: Trial) -> tuple:
        return (-f1(t), fph(t), -recall(t), t.changes, t.index)

    eligible = [t for t in trials if t.meets(fp_cap)]
    if eligible:
        return min(eligible, key=order), True
    # No setting meets the cap: the best F1 overall, flagged (METHODOLOGY 8.1).
    return min(trials, key=order), False


# -------------------------------------------------------------------- outputs


def _flat(overrides: Overrides) -> dict[str, Any]:
    return {
        f"{section}.{key}": (json.dumps(value) if isinstance(value, list | dict) else value)
        for section, values in overrides.items()
        for key, value in values.items()
    }


def write_trials(trials: Sequence[Trial], path: Path, fp_cap: float) -> Path:
    """All trials with their metrics (aggregated numbers only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    param_columns = list(_flat(trials[0].overrides)) if trials else []
    metric_columns = ["tp", "fp", "fn", "observed_hours", "precision", "recall", "f1"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["trial", *param_columns, *metric_columns, "fp_per_hour", "meets_cap"])
        for t in trials:
            m = t.metrics.to_dict()
            writer.writerow(
                [
                    t.index,
                    *_flat(t.overrides).values(),
                    *(m[c] for c in metric_columns),
                    m["fp_per_hour"],
                    t.meets(fp_cap),
                ]
            )
    return path


def selected_yaml(trial: Trial, meets_cap: bool, fp_cap: float, summary: Mapping[str, Any]) -> str:
    """Override file with the chosen values, usable with ``--local``."""
    m = trial.metrics
    header = [
        "# Calibrated values chosen by scripts/calibrate.py (docs/METHODOLOGY.md section 8).",
        f"# Created: {summary['created_utc']}  grid trials: {summary['trials']}",
        f"# Calibration split: {summary['sessions']} sessions, {m.observed_hours:.2f} h, "
        f"{m.tp + m.fn} lighting labels",
        f"# Calibration result: F1 {_fmt(m.f1)}, precision {_fmt(m.precision)}, "
        f"recall {_fmt(m.recall)}, {_fmt(m.fp_per_hour)} FP/h "
        f"(cap {fp_cap:g}: {'met' if meets_cap else 'NOT met'})",
        "# Final test, once:",
        "#   smoking-counter evaluate --split test --local <this file>",
    ]
    body = yaml.safe_dump(trial.overrides, sort_keys=False, default_flow_style=False)
    return "\n".join(header) + "\n" + body


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def report_markdown(
    trials: Sequence[Trial],
    chosen: Trial,
    meets_cap: bool,
    fp_cap: float,
    summary: Mapping[str, Any],
    top: int = 10,
) -> str:
    keys = list(_flat(chosen.overrides))
    ranked = sorted(
        trials,
        key=lambda t: (
            not t.meets(fp_cap),
            -(t.metrics.f1 or 0.0),
            t.metrics.fp_per_hour or 0.0,
            t.index,
        ),
    )[:top]
    lines = [
        "# Calibration (calibration split only)",
        "",
        f"- created (UTC): {summary['created_utc']}",
        f"- base config hash: `{summary['base_hash']}`",
        f"- sessions: {summary['sessions']}, recorded hours: {chosen.metrics.observed_hours:.2f}, "
        f"lighting labels: {chosen.metrics.tp + chosen.metrics.fn}",
        f"- grid: {summary['trials']} trials; selection: highest F1 with FP/h <= {fp_cap:g}",
        f"- cap met: {'yes' if meets_cap else 'NO (highest F1 overall chosen instead)'}",
        "",
        "## Chosen setting",
        "",
        *(f"- `{k}`: {v}" for k, v in _flat(chosen.overrides).items()),
        "",
        "| TP | FP | FN | precision | recall | F1 | FP/h |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        _metrics_row(chosen.metrics),
        "",
        f"## Top {len(ranked)} trials",
        "",
        "| trial | " + " | ".join(keys) + " | TP | FP | FN | precision | recall | F1 | FP/h |",
        "|---:|" + "---|" * len(keys) + "---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in ranked:
        values = " | ".join(str(v) for v in _flat(t.overrides).values())
        lines.append(f"| {t.index} | {values} {_metrics_row(t.metrics)}")
    return "\n".join(lines) + "\n"


def _metrics_row(m: Metrics) -> str:
    return (
        f"| {m.tp} | {m.fp} | {m.fn} | {_fmt(m.precision)} | {_fmt(m.recall)} | "
        f"{_fmt(m.f1)} | {_fmt(m.fp_per_hour)} |"
    )


# ------------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="calibrate.py",
        description="Grid-search flame and event thresholds on the calibration split "
        "(docs/METHODOLOGY.md section 8). The test split is never read.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--local", type=Path, help="override file merged on top of --config (none by default)"
    )
    parser.add_argument("--grid", type=Path, default=Path("configs/calibration_grid.yaml"))
    parser.add_argument("--recordings", type=Path, help="default: storage.recordings_dir")
    parser.add_argument("--labels", type=Path, help="default: labels.csv in the recordings folder")
    parser.add_argument("--splits", type=Path, help="default: splits.csv in the recordings folder")
    parser.add_argument(
        "--fp-cap",
        type=float,
        default=DEFAULT_FP_CAP,
        help=f"maximum false positives per hour (default: {DEFAULT_FP_CAP})",
    )
    parser.add_argument("--output", type=Path, default=Path("reports/calibration"))
    parser.add_argument("--no-cache", action="store_true", help="recompute every track")
    return parser


def main(
    argv: Sequence[str] | None = None, detector_factory: Callable[[], Any] | None = None
) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        base = load_config(args.config, args.local)
        grid = Grid.load(args.grid, base)
        recordings_dir = args.recordings or Path(base.storage.recordings_dir)
        recordings = find_recordings(recordings_dir)
        labels = load_labels(args.labels or recordings_dir / "labels.csv")
        splits = load_splits(args.splits or recordings_dir / "splits.csv")
    except (ConfigError, LabelError, OSError) as exc:
        print(f"calibrate: {exc}", file=sys.stderr)
        return 2

    sessions = sorted(s for s, split in splits.items() if split == "calibration")
    missing = [s for s in sessions if s not in recordings]
    if missing or not sessions:
        problem = f"no video for {', '.join(missing)}" if missing else "no calibration sessions"
        print(f"calibrate: {problem}", file=sys.stderr)
        return 2
    calibration_labels = [lb for lb in labels if lb.session_id in sessions]

    if detector_factory is None:
        from smoking_counter.models import ModelError
        from smoking_counter.pipeline import landmark_detector_factory

        try:
            detector_factory = landmark_detector_factory(base)
        except ModelError as exc:
            print(f"calibrate: {exc}", file=sys.stderr)
            return 2

    print(
        f"{len(sessions)} calibration sessions, {len(calibration_labels)} labels, "
        f"{grid.size} trials ({len(grid.flame_settings())} flame x "
        f"{len(grid.event_settings())} event settings)",
        flush=True,
    )
    cache_dir = None if args.no_cache else args.output / "cache"
    tracks = []
    for i, session in enumerate(sessions, start=1):
        print(f"[{i}/{len(sessions)}] {recordings[session].name}", flush=True)
        tracks.append(
            load_or_extract(
                recordings[session], base, grid.flame_settings(), detector_factory, cache_dir
            )
        )
    trials = search(tracks, calibration_labels, base, grid)
    chosen, meets_cap = select(trials, args.fp_cap)

    from datetime import UTC, datetime

    summary = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "trials": len(trials),
        "sessions": len(sessions),
        "base_hash": config_hash(base),
    }
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_trials(trials, out / "trials.csv", args.fp_cap)
    (out / "selected.yaml").write_text(
        selected_yaml(chosen, meets_cap, args.fp_cap, summary), encoding="utf-8"
    )
    report = report_markdown(trials, chosen, meets_cap, args.fp_cap, summary)
    (out / "calibration.md").write_text(report, encoding="utf-8")
    print()
    print(report)
    print(f"Written: {out / 'calibration.md'}, {out / 'trials.csv'}, {out / 'selected.yaml'}")
    print(
        "Final test (once): smoking-counter evaluate --split test "
        f"--local {(out / 'selected.yaml').as_posix()}"
    )
    return 0
