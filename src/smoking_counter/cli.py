"""Command-line entry point: ``smoking-counter``.

Subcommands:

* ``run``: read the phone stream, apply the motion gate and run hand/face
  landmark detection on frames with motion. Event detection is not
  implemented yet, so it reports statistics only.
* ``models``: download or check the MediaPipe model files.
* ``analyze``: reports and charts from stored events (issue #12, not yet).
* ``evaluate``: offline evaluation against labeled recordings (issue #14, not yet).

Global options (accepted before or after the subcommand):

* ``--config PATH``: main YAML file, default ``configs/default.yaml``.
  If a ``local.yaml`` exists next to it, it is merged on top automatically.
* ``--local PATH``: explicit override file instead of the automatic one.
* ``--log-level LEVEL``: DEBUG, INFO, WARNING or ERROR.

Exit codes: 0 success, 1 runtime error, 2 invalid usage or configuration,
3 subcommand not implemented yet.
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from smoking_counter import __version__
from smoking_counter.config import Config, ConfigError, find_local_override, load_config

if TYPE_CHECKING:
    from smoking_counter.capture import FrameSource
    from smoking_counter.features import ProximityFeature
    from smoking_counter.flame import FlameResult
    from smoking_counter.landmarks import FrameLandmarks

logger = logging.getLogger("smoking_counter")

DEFAULT_CONFIG = Path("configs/default.yaml")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_NOT_IMPLEMENTED = 3

FLAME_GAP_S = 1.0
"""A flame seen after this many seconds without one is reported as a new sighting."""


def build_parser() -> argparse.ArgumentParser:
    # Options shared by the main parser and every subcommand. SUPPRESS keeps a
    # value given before the subcommand from being reset by the subparser.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help=f"YAML configuration file (default: {DEFAULT_CONFIG})",
    )
    common.add_argument(
        "--local",
        type=Path,
        default=argparse.SUPPRESS,
        help="override file merged on top of --config (default: local.yaml next to it, if any)",
    )
    common.add_argument(
        "--log-level",
        choices=LOG_LEVELS,
        type=str.upper,
        default=argparse.SUPPRESS,
        help="logging verbosity (default: INFO)",
    )

    parser = argparse.ArgumentParser(
        prog="smoking-counter",
        description="Count lighting events from a phone camera stream "
        "(personal behavioral-measurement study).",
        parents=[common],
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    run = sub.add_parser(
        "run",
        parents=[common],
        help="read the phone stream and detect hands and face (event counting not yet)",
        description="Read the phone stream, skip static frames with the motion gate and run "
        "hand/face landmark detection on the rest. Prints statistics. No frames are saved.",
    )
    run.add_argument("--source", help="stream URL or video file; overrides capture.stream_url")
    run.add_argument(
        "--seconds", type=float, default=None, help="stop after this many seconds (default: Ctrl+C)"
    )
    run.add_argument(
        "--stats-interval",
        type=float,
        default=5.0,
        help="seconds between statistics lines (default: 5)",
    )
    infer = run.add_mutually_exclusive_group()
    infer.add_argument(
        "--no-landmarks",
        action="store_true",
        help="skip landmark detection (capture and motion gate only; no models needed)",
    )
    infer.add_argument(
        "--always-infer",
        action="store_true",
        help="run landmark detection on every frame, ignoring the motion gate "
        "(for measuring how much CPU the gate saves)",
    )
    run.set_defaults(handler=cmd_run)

    models = sub.add_parser(
        "models",
        parents=[common],
        help="download or check the MediaPipe model files",
        description="Manage the MediaPipe model files in landmarks.model_dir.",
    )
    models.add_argument(
        "action",
        choices=("download", "status"),
        help="download: fetch missing or invalid models; status: check them",
    )
    models.set_defaults(handler=cmd_models)

    analyze = sub.add_parser(
        "analyze", parents=[common], help="daily/hourly counts and charts (not implemented yet)"
    )
    analyze.set_defaults(handler=_not_implemented("analyze", 12))

    evaluate = sub.add_parser(
        "evaluate",
        parents=[common],
        help="evaluate against labeled recordings (not implemented yet)",
    )
    evaluate.set_defaults(handler=_not_implemented("evaluate", 14))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(getattr(args, "log_level", "INFO"))

    config_path: Path = getattr(args, "config", DEFAULT_CONFIG)
    local_path: Path | None = getattr(args, "local", None) or find_local_override(config_path)
    try:
        config = load_config(config_path, local_path)
    except ConfigError as exc:
        print(f"smoking-counter: {exc}", file=sys.stderr)
        return EXIT_USAGE
    logger.info(
        "Loaded config %s%s", config_path, f" + {local_path}" if local_path is not None else ""
    )
    return args.handler(args, config)


# ------------------------------------------------------------------------- models


def cmd_models(args: argparse.Namespace, config: Config) -> int:
    from smoking_counter.models import MODELS, ModelError, download_missing, is_valid

    model_dir = Path(config.landmarks.model_dir)
    if args.action == "download":
        try:
            installed = download_missing(model_dir)
        except ModelError as exc:
            print(f"smoking-counter: {exc}", file=sys.stderr)
            return EXIT_ERROR
        if not installed:
            print(f"All models already present and verified in {model_dir}.")
    ok = True
    for spec in MODELS.values():
        valid = is_valid(spec, model_dir)
        ok = ok and valid
        state = "ok" if valid else "MISSING or INVALID"
        print(f"{spec.filename:<24} {state:<18} {spec.size / 1e6:.1f} MB  {spec.description}")
    if not ok:
        print("Run `smoking-counter models download` to fetch missing models.")
    return EXIT_OK if ok else EXIT_ERROR


# ---------------------------------------------------------------------------- run


def cmd_run(args: argparse.Namespace, config: Config) -> int:
    # Imported here so `--help` and config errors do not pay the OpenCV import cost.
    from smoking_counter.capture import FrameSource
    from smoking_counter.event_fsm import FrameSignals, LightingEventFSM
    from smoking_counter.features import ProximityTracker
    from smoking_counter.flame import FlameDetector, flame_roi
    from smoking_counter.motion_gate import InferenceScheduler, MotionGate

    cap = config.capture
    source = args.source or cap.stream_url
    if config.privacy.record_frames:
        logger.warning("privacy.record_frames is set, but recording is not implemented yet (#11)")

    detector = None
    if not args.no_landmarks:
        from smoking_counter.landmarks import LandmarkDetector
        from smoking_counter.models import ModelError, require_models

        try:
            paths = require_models(config.landmarks.model_dir)
        except ModelError as exc:
            print(f"smoking-counter: {exc}", file=sys.stderr)
            return EXIT_USAGE
        lm = config.landmarks
        detector = LandmarkDetector(
            paths["hand"],
            paths["face"],
            max_hands=lm.max_hands,
            min_hand_confidence=lm.min_hand_confidence,
            min_face_confidence=lm.min_face_confidence,
        )
    logger.info("Events are printed only: storage is not implemented yet (#11)")
    logger.info("Source: %s (target %.1f FPS, %dx%d)", source, cap.target_fps, *cap.resolution)
    if args.always_infer:
        logger.info("--always-infer: landmark detection runs on every frame")

    mg = config.motion_gate
    gate = MotionGate(method=mg.method, threshold=mg.motion_threshold, hold_s=mg.hold_s)
    scheduler = InferenceScheduler(hold_s=mg.hold_s, always=args.always_infer)
    fe = config.features
    proximity = ProximityTracker(
        threshold=fe.hand_to_mouth_threshold,
        window=fe.smoothing_window,
        hysteresis=fe.hysteresis,
        face_memory_s=fe.face_memory_s,
    )
    fl = config.flame
    flame_detector = FlameDetector(
        hsv_ranges=[(r.lower, r.upper) for r in fl.hsv_ranges],
        min_blob_area=fl.min_blob_area,
        max_blob_area=fl.max_blob_area,
        core_value=fl.core_value,
        min_peak_value=fl.min_peak_value,
        min_color_fraction=fl.min_color_fraction,
        min_fill_ratio=fl.min_fill_ratio,
    )
    last_flame_ts: float | None = None
    ev = config.events
    fsm = LightingEventFSM(
        event_window_s=ev.event_window_s,
        cooldown_s=ev.cooldown_s,
        min_flame_frames=ev.min_flame_frames,
        max_flame_gap_s=ev.max_flame_gap_s,
        max_hand_distance=ev.max_hand_distance,
    )
    window = _StatsWindow()
    total = _StatsWindow()
    reconnects_seen = 0

    src = FrameSource(
        source,
        target_fps=cap.target_fps,
        resolution=cap.resolution,
        reconnect_interval_s=cap.reconnect_interval_s,
        stall_timeout_s=cap.stall_timeout_s,
    )
    try:
        src.start()
    except FileNotFoundError as exc:
        print(f"smoking-counter: {exc}", file=sys.stderr)
        if detector is not None:
            detector.close()
        return EXIT_ERROR

    start = time.monotonic()
    next_report = start + args.stats_interval
    try:
        while args.seconds is None or time.monotonic() - start < args.seconds:
            frame = src.read(timeout=1.0)
            if frame is None and src.finished:
                break
            if frame is not None:
                if src.stats.reconnects != reconnects_seen:
                    # The scene may have changed while disconnected: relearn it.
                    reconnects_seen = src.stats.reconnects
                    gate.reset()
                    scheduler.reset()
                    proximity.reset()
                    last_flame_ts = None
                # Frames are processed in memory only and never written to disk.
                t0 = time.perf_counter()
                result = gate.update(frame.image, frame.timestamp)
                gate_ms = (time.perf_counter() - t0) * 1000
                landmarks = None
                by_hand = False
                if detector is not None and scheduler.should_infer(result.is_open, frame.timestamp):
                    by_hand = not result.is_open and not scheduler.always
                    landmarks = detector.detect(frame.image, frame.timestamp)
                    scheduler.observe(landmarks.hand_near_face(), frame.timestamp)
                    feature = proximity.update(landmarks)
                    roi = flame_roi(
                        feature.face,
                        landmarks.hands,
                        (frame.image.shape[1], frame.image.shape[0]),
                        mouth_face_widths=fl.roi_face_widths,
                        hand_margin_face_widths=fl.hand_margin_face_widths,
                    )
                    flame = flame_detector.detect(frame.image, roi)
                    event = fsm.update(
                        FrameSignals(
                            frame.timestamp,
                            feature.smoothed,
                            flame.present,
                            flame.confidence,
                        )
                    )
                else:
                    feature = None
                    flame = None
                    event = None
                if flame is not None and flame.present:
                    # A flame after at least FLAME_GAP_S without one is a new sighting.
                    if last_flame_ts is None or frame.timestamp - last_flame_ts > FLAME_GAP_S:
                        print(
                            f"flame #{total.flame_sightings + 1}: area={flame.area}px "
                            f"peak_v={flame.peak_value} confidence={flame.confidence:.2f}",
                            flush=True,
                        )
                        for w in (window, total):
                            w.flame_sightings += 1
                    last_flame_ts = frame.timestamp
                if feature is not None and feature.approach:
                    total_approaches = total.approaches + 1
                    print(
                        f"approach #{total_approaches}: hand at mouth, "
                        f"distance={feature.smoothed:.2f} face widths",
                        flush=True,
                    )
                if event is not None:
                    # The FSM is not reset on reconnect, so the cooldown survives it.
                    clock = time.strftime("%H:%M:%S", time.localtime(frame.wall_time))
                    print(
                        f"EVENT #{fsm.events_emitted}: lighting at {clock} "
                        f"confidence={event.confidence:.2f} "
                        f"flame_frames={event.flame_frames} "
                        f"hand_distance={event.min_hand_distance:.2f}",
                        flush=True,
                    )
                for w in (window, total):
                    w.events += int(event is not None)
                    w.add(result.is_open, result.motion_ratio, gate_ms, landmarks, by_hand)
                    w.add_feature(feature)
                    w.add_flame(flame)
            if time.monotonic() >= next_report:
                next_report += args.stats_interval
                _print_stats(src, window)
                window = _StatsWindow()
    except KeyboardInterrupt:
        logger.info("Stopped by user")
    finally:
        src.stop()
        if detector is not None:
            detector.close()
    _print_stats(src, total, final=True)
    return EXIT_OK


class _StatsWindow:
    """Counters over a reporting interval (or the whole run)."""

    def __init__(self) -> None:
        self.frames = 0
        self.open_frames = 0
        self.max_ratio = 0.0
        self.gate_ms = 0.0
        self.infer_frames = 0
        self.face_frames = 0
        self.hand_frames = 0
        self.both_frames = 0
        self.infer_ms = 0.0
        self.by_hand_frames = 0
        self.near_face_frames = 0
        self.distances: list[float] = []
        self.face_widths: list[float] = []
        self.near_frames = 0
        self.approaches = 0
        self.flame_frames = 0
        self.flame_sightings = 0
        self.events = 0
        self.flame_ms: list[float] = []
        self.flame_areas: list[int] = []
        self.flame_conf = 0.0
        self.wall_start = time.monotonic()
        self.cpu_start = time.process_time()

    def add(
        self,
        is_open: bool,
        ratio: float,
        gate_ms: float,
        landmarks: FrameLandmarks | None,
        by_hand: bool = False,
    ) -> None:
        self.frames += 1
        self.open_frames += int(is_open)
        self.max_ratio = max(self.max_ratio, ratio)
        self.gate_ms += gate_ms
        if landmarks is not None:
            self.infer_frames += 1
            self.face_frames += int(landmarks.has_face)
            self.hand_frames += int(landmarks.has_hand)
            self.both_frames += int(landmarks.has_face and landmarks.has_hand)
            self.infer_ms += landmarks.inference_ms
            self.by_hand_frames += int(by_hand)
            self.near_face_frames += int(landmarks.hand_near_face())
            if landmarks.face is not None:
                self.face_widths.append(landmarks.face.width)

    def add_feature(self, feature: ProximityFeature | None) -> None:
        if feature is None:
            return
        if feature.smoothed is not None:
            self.distances.append(feature.smoothed)
        self.near_frames += int(feature.near)
        self.approaches += int(feature.approach)

    def add_flame(self, flame: FlameResult | None) -> None:
        if flame is None or flame.roi is None:
            return
        self.flame_ms.append(flame.processing_ms)
        if flame.present:
            self.flame_frames += 1
            self.flame_areas.append(flame.area)
            self.flame_conf = max(self.flame_conf, flame.confidence)

    def summary(self) -> str:
        wall = time.monotonic() - self.wall_start
        cpu = 100 * (time.process_time() - self.cpu_start) / wall if wall > 0 else 0.0
        if self.frames == 0:
            return f"cpu={cpu:.0f}% gate_open=-"
        parts = [
            f"cpu={cpu:.0f}%",
            f"gate_open={100 * self.open_frames / self.frames:.0f}%",
            f"motion_max={self.max_ratio:.3f}",
            f"gate_ms={self.gate_ms / self.frames:.2f}",
        ]
        if self.infer_frames:
            n = self.infer_frames
            parts += [
                f"inferred={n}",
                f"face={100 * self.face_frames / n:.0f}%",
                f"hand={100 * self.hand_frames / n:.0f}%",
                f"both={100 * self.both_frames / n:.0f}%",
                f"hand_near_face={100 * self.near_face_frames / n:.0f}%",
                f"kept_by_hand={self.by_hand_frames}",
                f"lm_ms={self.infer_ms / n:.1f}",
                f"at_mouth={100 * self.near_frames / n:.0f}%",
                f"approaches={self.approaches}",
            ]
            if self.face_widths:
                w = sorted(self.face_widths)
                parts.append(f"face_w={w[len(w) // 2]:.0f}px")
            if self.distances:
                d = sorted(self.distances)
                parts.append(f"h2m_min={d[0]:.2f} h2m_med={d[len(d) // 2]:.2f}")
            parts += [
                f"flame={100 * self.flame_frames / n:.0f}%",
                f"flames={self.flame_sightings}",
                f"events={self.events}",
            ]
            if self.flame_ms:
                parts.append(f"flame_ms={statistics.mean(self.flame_ms):.2f}")
            if self.flame_areas:
                parts.append(
                    f"flame_area_max={max(self.flame_areas)} flame_conf_max={self.flame_conf:.2f}"
                )
        return " ".join(parts)


def _print_stats(src: FrameSource, window: _StatsWindow, final: bool = False) -> None:
    s = src.stats
    prefix = "done:" if final else "stats:"
    print(
        f"{prefix} fps={s.measured_fps:.1f} emitted={s.frames_emitted} read={s.frames_read} "
        f"dropped={s.frames_dropped} reconnects={s.reconnects} connected={s.connected} "
        f"{window.summary()}",
        flush=True,
    )


def _not_implemented(name: str, issue: int):
    def handler(args: argparse.Namespace, config: Config) -> int:
        print(f"smoking-counter {name}: not implemented yet (see issue #{issue}).", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED

    return handler


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
